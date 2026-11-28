import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtemp, mkdir, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.env.FOOD_CAMERA_OUTPUT || 'runs/camera_capture');
const galleryPhoto = resolve('data/raw/food-101/images/hamburger/100057.jpg');
const cameraPhoto = resolve('data/raw/food-101/images/french_fries/1008163.jpg');
const directory = await mkdtemp(join(tmpdir(), 'food-camera-'));
const video = join(directory, 'meal.y4m');
const tooManyPixels = join(directory, 'over-pixel-limit.png');
const checks = [];
let browser;
try {
  await mkdir(output, {recursive: true});
  // Feed a known food image through Chromium's video device and getUserMedia.
  execFileSync('.venv-sitting-posture/bin/python', ['-c', `
from PIL import Image, ImageOps
from pathlib import Path
import sys
with Image.open(sys.argv[1]) as source:
    image = ImageOps.pad(source.convert('RGB'), (640, 480)).convert('YCbCr')
y, cb, cr = image.split()
frame = b'FRAME\\n' + y.tobytes() + cb.resize((320, 240), Image.Resampling.BOX).tobytes() + cr.resize((320, 240), Image.Resampling.BOX).tobytes()
Path(sys.argv[2]).write_bytes(b'YUV4MPEG2 W640 H480 F10:1 Ip A1:1 C420jpeg\\n' + frame * 3)
Image.new('1', (5000, 4001)).save(sys.argv[3])
`, cameraPhoto, video, tooManyPixels]);
  browser = await openBrowser(url, {width: 390, height: 844, chromeArgs: [
    '--use-fake-device-for-media-stream', '--use-file-for-fake-video-capture=' + video
  ]});
  const {call, capture, choose, click, evaluate, until, upload} = browser;
  const permission = setting => call('Browser.setPermission', {
    origin: new URL(url).origin, permission: {name: 'camera'}, setting
  });
  await until("typeof info !== 'undefined' && info?.model_ready");
  await choose('#recognitionProfile', 'food101');
  await choose('#mode', 'single');
  await upload('#photo', galleryPhoto);
  await until("document.querySelector('#predictions .choose-prediction') && !$('photo').disabled");
  await click('#predictions .choose-prediction');
  await choose('#grams', '137', 'input');
  const meal = () => evaluate("[$('photo').files[0]?.name, $('preview').src, $('food').value, $('grams').value, $('predictions').textContent]");
  const original = await meal();
  assert(original[2] && original[3] === '137');

  const corrupt = join(directory, 'broken.jpg'), tooBig = join(directory, 'over-byte-limit.jpg');
  await writeFile(corrupt, 'broken image');
  await writeFile(tooBig, Buffer.alloc(8000001));
  for (const [path, reason] of [[corrupt, '无法读取'], [tooBig, '8 MB']]) {
    await upload('#photo', path);
    await until(`$('uploadStatus').className === 'error' && $('uploadStatus').textContent.includes(${JSON.stringify(reason)})`);
    assert(await evaluate("$('oversizedPhotoAction').hidden"));
    assert.deepEqual(await meal(), original);
  }
  checks.push('Corrupt files and files over the byte limit preserve the current work.');

  await upload('#photo', tooManyPixels);
  await until("!$('oversizedPhotoAction').hidden && $('uploadStatus').textContent.includes('2000 万像素')");
  assert.deepEqual(await meal(), original);
  await evaluate(`window.realCanvasEncoder = HTMLCanvasElement.prototype.toBlob;
    HTMLCanvasElement.prototype.toBlob = callback => callback(null);`);
  await click('#resizeOversizedPhoto');
  await until("$('oversizedPhotoStatus').textContent.includes('未能缩小') && !$('resizeOversizedPhoto').disabled");
  assert.deepEqual(await meal(), original);
  await evaluate(`HTMLCanvasElement.prototype.toBlob = callback => { window.finishOldResize = callback; };`);
  await click('#resizeOversizedPhoto');
  await until('typeof window.finishOldResize === "function"');
  await click('#cancelOversizedPhoto');
  await evaluate('window.finishOldResize(new Blob(["stale"], {type:"image/jpeg"})); HTMLCanvasElement.prototype.toBlob = window.realCanvasEncoder');
  assert(await evaluate("$('oversizedPhotoAction').hidden"));
  assert.deepEqual(await meal(), original);
  checks.push('An oversized image is offered for local resizing and a failed or canceled encoder does not touch the meal.');

  await evaluate(`window.decodeImage = HTMLImageElement.prototype.decode;
    HTMLImageElement.prototype.decode = function () {
      HTMLImageElement.prototype.decode = window.decodeImage;
      return window.decodeImage.call(this).then(() => new Promise(resolve => { window.finishOldPhoto = resolve; }));
    };`);
  await upload('#photo', cameraPhoto);
  await until('typeof window.finishOldPhoto === "function"');
  await upload('#photo', corrupt);
  await until("$('uploadStatus').className === 'error' && $('uploadStatus').textContent.includes('无法读取')");
  await evaluate('window.finishOldPhoto()');
  assert.deepEqual(await meal(), original);
  checks.push('A slow previous selection cannot replace the meal after a newer selection has failed.');
  const {root} = await call('DOM.getDocument');
  const {nodeId} = await call('DOM.querySelector', {nodeId: root.nodeId, selector: '#photo'});
  await call('DOM.setFileInputFiles', {nodeId, files: []});
  assert.deepEqual(await meal(), original);
  checks.push('An empty change from the native file chooser restores the current photo.');

  await permission('denied');
  await upload('#photo', tooManyPixels);
  await until("!$('oversizedPhotoAction').hidden && !$('resizeOversizedPhoto').disabled");
  await evaluate(`window.finishOldResize = null;
    HTMLCanvasElement.prototype.toBlob = callback => { window.finishOldResize = callback; };`);
  await click('#resizeOversizedPhoto');
  await until('typeof window.finishOldResize === "function"');
  await click('#openCamera');
  await until("$('cameraDialog').open && !$('cameraChooseFile').hidden");
  await evaluate('window.finishOldResize(new Blob(["stale"], {type:"image/jpeg"})); HTMLCanvasElement.prototype.toBlob = window.realCanvasEncoder');
  assert(await evaluate("$('cameraDialog').open && $('oversizedPhotoAction').hidden"));
  assert.match(await evaluate("$('cameraStatus').textContent"), /权限/);
  await click('#cancelCamera');
  assert.deepEqual(await meal(), original);
  checks.push('Permission denial offers gallery and keeps the in-progress meal.');

  await permission('granted');
  await click('#openCamera');
  await until("!$('takePhoto').disabled && $('cameraVideo').videoWidth > 0");
  await evaluate("window.testCameraTrack = $('cameraVideo').srcObject.getVideoTracks()[0]");
  await click('#takePhoto');
  assert.equal(await evaluate('window.testCameraTrack.readyState'), 'ended');
  assert.equal(await evaluate("$('cameraStill').hidden"), false);
  assert.equal(await evaluate("$('usePhoto').textContent"), '使用照片并替换当前餐盘');
  assert.deepEqual(await meal(), original);
  await capture(join(output, 'mobile_review.png'));
  checks.push('390px preview holds the real draft for review; shutter releases the stream.');

  await click('#retakePhoto');
  await until("!$('takePhoto').disabled && $('cameraVideo').videoWidth > 0");
  await evaluate("window.testCameraTrack = $('cameraVideo').srcObject.getVideoTracks()[0]");
  await call('Input.dispatchKeyEvent', {type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27});
  await call('Input.dispatchKeyEvent', {type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27});
  await until("!$('cameraDialog').open");
  assert.equal(await evaluate('window.testCameraTrack.readyState'), 'ended');
  assert.deepEqual(await meal(), original);
  checks.push('Retake opens a fresh stream; Escape cancels it and retains dish, amount and photo.');

  await evaluate(`window.realGetCamera = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = options => new Promise(resolve => {
      window.finishLateCamera = async () => {
        const stream = await window.realGetCamera(options);
        window.lateTrack = stream.getVideoTracks()[0]; resolve(stream);
      };
    });`);
  await click('#openCamera');
  await until('typeof window.finishLateCamera === "function"');
  await click('#cancelCamera');
  await evaluate('window.finishLateCamera()');
  await until('window.lateTrack?.readyState === "ended"');
  assert.deepEqual(await meal(), original);
  await evaluate('navigator.mediaDevices.getUserMedia = window.realGetCamera');
  checks.push('A stream granted after cancellation is immediately stopped.');

  await call('Emulation.setDeviceMetricsOverride', {width: 1200, height: 900, deviceScaleFactor: 1, mobile: false});
  await click('#openCamera');
  await until("!$('takePhoto').disabled && $('cameraVideo').videoWidth > 0");
  await click('#takePhoto'); await click('#usePhoto');
  await until("!$('cameraDialog').open && $('uploadStatus').textContent.includes('餐盘拍照.jpg') && document.querySelector('#predictions .choose-prediction') && !$('photo').disabled", 60000);
  const result = await meal();
  assert.equal(result[0], '餐盘拍照.jpg');
  assert.notEqual(result[1], original[1]);
  assert.equal(result[2], ''); assert.equal(result[3], '');
  assert.match(await evaluate("$('uploadStatus').textContent"), /640 × 480/);
  assert.match(await evaluate("document.querySelector('#predictions .choose-prediction').dataset.food"), /french_fries/);
  assert.equal(await evaluate("$('cameraVideo').srcObject"), null);
  checks.push('Adopting the shot runs the deployed classifier with fresh fields; fries are the top candidate.');
  assert.deepEqual(browser.errors, []);
  await writeFile(join(output, 'verification.json'), JSON.stringify({passed: true, checks,
    source_image: cameraPhoto, capture: 'Actual local Chrome getUserMedia with a file-backed virtual camera; no physical camera or mobile operating system was tested.',
    camera_result: result[4]}, null, 2) + '\n');
  console.log(checks.join('\n'));
} finally {
  await browser?.close();
  await rm(directory, {recursive: true, force: true});
}
