"""Apply the full DFood foreground audit to sealed, manually confirmed rice portions."""

from collections import Counter, defaultdict
import json

from audit_dfood_plate_reuse import OUT as SOURCE, digest, read, save, save_json
from prepare_dfood_weighed_masks import OUT


def main():
    path=OUT/"frozen/accepted.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    clusters=read(SOURCE/"source_components.json")
    audit=read(SOURCE/"component_audit.json")
    if audit["preview"] or not audit["component_disjoint"] or not audit["higher_resolution_evidence"]:
        raise ValueError("Incomplete global source audit")
    labels={n:k for k,items in clusters.items() for n in items}
    all_groups=defaultdict(list)
    for row in rows:
        all_groups[labels[row["nutr"]]].append(row)
    retained=[];dropped=[]
    priority=("held_out","calibration","development","train")
    for component,members in sorted(all_groups.items()):
        keep=min(members,key=lambda r:(priority.index(r["role"]),r["id"]))
        retained.append(keep)
        if len(members)>1:
            dropped.append({"component":component,"kept":keep["id"],"excluded":sorted(r["id"] for r in members if r!=keep)})
    if len({labels[r["nutr"]] for r in retained})!=len(retained):
        raise ValueError("Repeated or overlapping food foreground components")
    dest=OUT/"global_component_filtered"
    dest.mkdir(exist_ok=False)
    content="".join(json.dumps(r)+"\n" for r in sorted(retained,key=lambda r:r["id"])).encode()
    save(dest/"accepted.jsonl",content)
    summary={"manifest_sha256":digest(content),"parent_manifest_sha256":digest(path.read_bytes()),
             "source_audit_sha256":digest((SOURCE/"component_audit.json").read_bytes()),
             "source_components_sha256":digest((SOURCE/"source_components.json").read_bytes()),
             "retained":len(retained),"dropped":len(rows)-len(retained),"roles":dict(Counter(r["role"] for r in retained)),
             "groups_per_role":{role:len({r["group"] for r in retained if r["role"]==role}) for role in priority},
             "groups":dropped}
    save_json(dest/"overlap_audit.json",summary)
    print({k:v for k,v in summary.items() if k!="groups"})


if __name__=="__main__":main()
