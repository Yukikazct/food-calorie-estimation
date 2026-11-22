"""Describe named-food, meal-event, and portion-size coverage of the fixed deployment candidate."""
import csv
from collections import Counter, defaultdict
import json
from statistics import mean

from prepare_chinese_plate_meals import OUT as MEALS
from prepare_chinese_portions import DATASET
from prepare_dishseg_pilot import write_json
from study_chinese_plate_depth import EXPERIMENT
from train_chinese_portion_menu import read


def main():
    photos = {r["id"]:r for r in read(DATASET/"photos.json")}
    foods = {r["id"]:r["name"] for r in read(DATASET/"menu.json")}
    meals = read(MEALS/"meals.json")
    lock = read(EXPERIMENT/"locked.json")
    decision = read(EXPERIMENT/"decision.json")
    name_stats = defaultdict(Counter)
    grouped = defaultdict(lambda:defaultdict(list))
    dish_size = defaultdict(list)
    plate_sizes = defaultdict(list)
    bins = {"1 道": [0,0,0], "2 道":[0,0,0], "3 道及以上":[0,0,0]}
    with (EXPERIMENT/"held_out_names.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            truth = {p["food_id"] for p in photos[r["photo"]]["portions"]}
            guesses = list(map(int,r["predicted"].split()))
            for code in truth | set(guesses):
                s = name_stats[code]
                s["actual"]+=code in truth
                s["suggested"]+=code in guesses
                s["hit"]+=code in truth and code in guesses
            group = "1 道" if len(truth)==1 else "2 道" if len(truth)==2 else "3 道及以上"
            bins[group][0]+=1
            bins[group][1]+=len(truth)
            bins[group][2]+=len(truth.intersection(guesses))
    held_meals=set()
    seen = set()
    scope=lock["tasks"]["portion_scope"]
    with (EXPERIMENT/"held_out_predictions.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            key=r["photo"]
            meal=meals[key]
            if meal:
                held_meals.add(meal)
            if key not in seen:
                seen.add(key)
                actual,pred=float(r["actual_total"]),float(r["estimated_total"])
                old=float(r["existing_total"])
                size="<100 g" if actual<100 else "100–249 g" if actual<250 else "≥250 g"
                plate_sizes[size].append((abs(actual-pred),pred-actual))
                if meal:
                    grouped["total"][meal].append((abs(actual-pred),abs(actual-old)))
            if scope and r["supported" if scope=="all" else "dev_selected"]=="True":
                actual,pred=float(r["actual_grams"]),float(r["estimated_grams"])
                old=float(r["training_dish_median"])
                size="<50 g" if actual<50 else "50–99 g" if actual<100 else "≥100 g"
                dish_size[size].append((abs(actual-pred),pred-actual))
                if meal:
                    grouped["portion"][meal].append((abs(actual-pred),abs(actual-old)))
    by_dish = [{"code":k,"name":foods[k],**s} for k,s in sorted(name_stats.items())]
    def sizes(groups):
        return {k:{"n":len(v),"mae":mean(x for x,_ in v),"bias":mean(y for _,y in v)} for k,v in groups.items()}
    result = {"release":decision["passed"], "held_out_meals_located":len(held_meals),
              "names":{"seen_in_truth":sum(s["actual"]>0 for s in name_stats.values()),
                       "ever_suggested":sum(s["suggested"]>0 for s in name_stats.values()),
                       "ever_correct":sum(s["hit"]>0 for s in name_stats.values()),
                       "macro_recall":mean(s["hit"]/s["actual"] for s in name_stats.values() if s["actual"]),
                       "by_plate_complexity":{k:{"photos":v[0],"targets":v[1],"hits":v[2]} for k,v in bins.items()},
                       "by_dish":by_dish},
              "meal_event_balanced_mae":{k:{"events":len(v),"candidate":mean(mean(a for a,_ in e) for e in v.values()),
                                         "baseline":mean(mean(b for _,b in e) for e in v.values())} for k,v in grouped.items()},
              "total_size":sizes(plate_sizes),"named_size":sizes(dish_size)}
    write_json(EXPERIMENT/"coverage.json",result)
    print(json.dumps({k:v for k,v in result["names"].items() if k!="by_dish"},ensure_ascii=False))


if __name__=="__main__":
    main()
