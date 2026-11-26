"""Verify single-ingredient additions and produce blinded sheets from their original overhead frames."""
from collections import defaultdict
from hashlib import sha256

from PIL import Image, ImageDraw, ImageFont, ImageOps

from prepare_clip_named_portions import ROOT, TRAIN, digest, read, write
from prepare_clip_presence import OUT


def additions(rows,names):
    sessions=defaultdict(list)
    for r in rows:
        sessions[r["group"]].append(r)
    pairs=[]
    for group,sequence in sorted(sessions.items()):
        ordered=sorted(sequence,key=lambda r:r["photo"])
        for previous,current in zip(ordered,ordered[1:]):
            name=current["last_added_name"]
            if name not in names or name in previous["grams"] or previous["image_sha256"]==current["image_sha256"]:
                continue
            seconds=int(current["photo"].split("_")[-1])-int(previous["photo"].split("_")[-1])
            before=previous["components_in_order"]
            after=current["components_in_order"]
            if not (0<seconds<=120 and len(after)==len(before)+1 and after[:-1]==before):
                continue
            if set(current["grams"])!=set(previous["grams"])|{name}:
                continue
            if any(current["grams"][n]!=value for n,value in previous["grams"].items()):
                continue
            assert current["grams"][name]>0 and current["validation_group"]==previous["validation_group"]
            uid=sha256((previous["photo"]+"|"+current["photo"]+"|"+name).encode()).hexdigest()
            pairs.append({"id":uid,"before":previous["photo"],"after":current["photo"],"ingredient":name,
                          "seconds":seconds,"group":group,"component":current["validation_group"]})
    return pairs


def prepare():
    rows=read(TRAIN/"train.json"); by={r["photo"]:r for r in rows}
    spec=read(OUT/"protocol.json")
    pairs=additions(rows,set(spec["names"]))
    selected=[]; seen=set()
    for pair in sorted(pairs,key=lambda p:p["id"],reverse=True):
        if pair["group"] not in seen:
            selected.append(pair); seen.add(pair["group"])
        if len(selected)==16:
            break
    write(OUT/"addition_pairs.json",{"protocol":digest(OUT/"protocol.json"),"pairs":pairs,"blind_review":selected})
    samples=OUT/"blind_review"
    samples.mkdir(exist_ok=True)
    font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf",17)
    for page in range(0,len(selected),4):
        sheet=Image.new("RGB",(740,1100),"white")
        draw=ImageDraw.Draw(sheet)
        for i,pair in enumerate(selected[page:page+4]):
            y=10+i*270
            draw.text((8,y),f'{page+i+1:02d}   {pair["ingredient"]}   |   left: earlier    right: later',font=font,fill="black")
            for j,side in enumerate(("before","after")):
                row=by[pair[side]]
                path=ROOT/row["path"]
                assert digest(path)==row["image_sha256"]
                with Image.open(path) as image:
                    thumb=ImageOps.contain(image.convert("RGB"),(356,228))
                    sheet.paste(thumb,(8+j*365+(356-thumb.width)//2,y+27+(228-thumb.height)//2))
        sheet.save(samples/f"page{page//4+1}.jpg",quality=91)
    print("Verified labels of",len(pairs),"consecutive additions,",len(seen),"blind review sessions")


if __name__=="__main__":
    prepare()
