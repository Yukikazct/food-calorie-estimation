// Small local Chrome DevTools client used by acceptance checks and demo capture.
import {spawn} from 'node:child_process';
import {mkdtemp, readFile, writeFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
export const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

export async function openBrowser(url, {width = 1200, height = 900, downloadPath, chromeArgs = []} = {}) {
  const profile = await mkdtemp(join(tmpdir(), 'food-progress-'));
  const chrome = spawn(process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    ['--headless=new', '--remote-debugging-port=0', '--no-first-run', '--no-default-browser-check',
      `--user-data-dir=${profile}`, `--window-size=${width},${height}`, ...chromeArgs, 'about:blank'], {stdio: 'ignore'});
  let socket;
  try {
    let port;
    for (let attempt = 0; attempt < 100; attempt++) {
      try {port = (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0]; break;}
      catch {await pause(100);}
    }
    if (!port) throw Error('Chrome failed to start');
    const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    socket = new WebSocket(pages.find(page => page.type === 'page').webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {socket.onopen = resolve; socket.onerror = reject;});
    let nextId = 0;
    const pending = new Map(), errors = [];
    socket.onmessage = event => {
      const message = JSON.parse(event.data);
      if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails);
      const waiter = pending.get(message.id);
      if (!waiter) return;
      pending.delete(message.id); clearTimeout(waiter.timer);
      message.error ? waiter.reject(Error(JSON.stringify(message.error))) : waiter.resolve(message.result);
    };
    const call = (method, params = {}) => new Promise((resolve, reject) => {
      const id = ++nextId;
      const timer = setTimeout(() => {pending.delete(id); reject(Error('CDP timeout: ' + method));}, 20000);
      pending.set(id, {resolve, reject, timer}); socket.send(JSON.stringify({id, method, params}));
    });
    const evaluate = async expression => {
      const result = await call('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
      if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
      return result.result.value;
    };
    const until = async (expression, timeout = 20000) => {
      const deadline = Date.now() + timeout;
      while (Date.now() < deadline) {const result = await evaluate(expression); if (result) return result; await pause(100);}
      throw Error('Browser wait timed out: ' + expression);
    };
    const click = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
    const choose = (selector, value, event = 'change') => evaluate(`{
      const node=document.querySelector(${JSON.stringify(selector)}); node.value=${JSON.stringify(value)};
      node.dispatchEvent(new Event(${JSON.stringify(event)}, {bubbles:true})); }`);
    const upload = async (selector, path) => {
      const {root} = await call('DOM.getDocument');
      const {nodeId} = await call('DOM.querySelector', {nodeId: root.nodeId, selector});
      await call('DOM.setFileInputFiles', {nodeId, files: [path]});
    };
    const capture = async (path, full = false) => {
      const shot = await call('Page.captureScreenshot', {format: 'png', captureBeyondViewport: full});
      await writeFile(path, Buffer.from(shot.data, 'base64'));
    };
    await call('Runtime.enable'); await call('Page.enable');
    await call('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: false});
    if (downloadPath) await call('Browser.setDownloadBehavior', {behavior: 'allow', downloadPath});
    await call('Page.navigate', {url});
    return {call, evaluate, until, click, choose, upload, capture, errors,
      close: async () => {socket.close(); chrome.kill('SIGTERM'); await pause(400); await rm(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 200});}};
  } catch (error) {
    socket?.close(); chrome.kill('SIGTERM'); await pause(400);
    await rm(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 200}); throw error;
  }
}
