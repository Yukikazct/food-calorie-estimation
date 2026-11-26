"""Resume missing source members serially, respecting server rate limits."""

import email.utils
import json
import time
from datetime import datetime, timezone

import requests
from collect_dfood_training_regions import RUN, VERIFIED, read, save, setup, verify
from prepare_dfood_weighed_masks import ARCHIVE_BYTES, URL, extract, load_member


def delay(response):
    value=response.headers.get('Retry-After','').strip()
    if value.isdigit():
        return max(10,int(value))
    if value:
        try:
            return max(10,(email.utils.parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds())
        except (ValueError,TypeError,OverflowError):
            pass
    return 30


def main():
    plan=read(RUN/'protocol.json')
    _,images,masks,stops=setup()
    client=requests.Session()
    client.headers.update({'Accept-Encoding':'identity','Referer':'https://www.scidb.cn/'})
    todo=[r for r in plan['selected'] if not (RUN/'assets'/f"{r['nutr']}.json").is_file()]
    for r in todo:
        for z in (images[r['seg']],masks[r['seg']]):
            try:
                load_member(z,stops,False)
                continue
            except FileNotFoundError:
                pass
            first,last=z.header_offset,stops[z.filename]-1
            for attempt in range(4):
                try:
                    with client.get(URL,headers={'Range':f'bytes={first}-{last}'},timeout=(12,65),stream=True) as response:
                        if response.status_code==429:
                            pause=delay(response)
                            print('rate limit, waiting',pause,'seconds',flush=True)
                            time.sleep(pause)
                            continue
                        if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {first}-{last}/{ARCHIVE_BYTES}':
                            raise ValueError(f'Unexpected original archive response {response.status_code}')
                        data=response.raw.read(last-first+2)
                    if len(data)!=last-first+1:
                        raise ValueError('Incomplete original member range')
                    save(VERIFIED/f'seg-{first}.png',extract(z,data))
                    break
                except (OSError,ValueError) as exc:
                    print('retry',r['nutr'],attempt+1,str(exc)[:160],flush=True)
                    time.sleep(5*(attempt+1))
            else:
                break
        else:
            item=verify(r,images,masks,stops,False)
            if item['image_sha256']!=r['image_sha256']:
                raise ValueError('Official files disagree on input RGB')
            save(RUN/'assets'/f"{r['nutr']}.json",(json.dumps(item,ensure_ascii=False,indent=2)+'\n').encode())
            print('verified',r['nutr'],len(list((RUN/'assets').glob('*.json'))),'/',len(plan['selected']),flush=True)
            time.sleep(2)
    present={p.stem for p in (RUN/'assets').glob('*.json')}
    missing=[r['nutr'] for r in plan['selected'] if r['nutr'] not in present]
    save(RUN/'resume_receipt.json',(json.dumps({'verified':len(present),'missing':missing},indent=2)+'\n').encode())


if __name__=='__main__':
    main()
