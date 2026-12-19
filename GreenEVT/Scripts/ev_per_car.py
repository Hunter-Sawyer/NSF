"""
Rewrite an ActivityGen route file so EV is a property of the car, not of
the trip.

activity_gen_assign_populations.assign_vehicles_new_vtype samples 15% of
<vehicle> elements, and each element is one trip, so most cars switch
between EV and gas from one trip to the next (854 of the 917 EV-using cars
in 6_179_rou.xml). The sim tracks battery and home charging per car
(ActivityGen key hXcY), so that breaks the chain from home charging to the
next trip.

This picks --share of the cars (seeded) and makes every trip of those cars
electric_vehicle and every trip of the others default. Only the type
attribute changes; the file is otherwise copied byte for byte.

    python ev_per_car.py 6_179_rou.xml 6_179_ev_per_car_rou.xml --share 0.15 --seed 42
"""
import argparse
import random
import re

VEHICLE = re.compile(r'(<vehicle\s+id="([^"]+)"\s+type=")(default|electric_vehicle)(")')


def car_key(vehicle_id):
    return vehicle_id.rsplit(":", 1)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("routes")
    p.add_argument("out")
    p.add_argument("--share", type=float, default=0.15, help="fraction of cars that are EVs (default 0.15)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.routes, encoding="utf-8") as f:
        text = f.read()
    if 'id="electric_vehicle"' not in text:
        raise SystemExit("no electric_vehicle vType in the file; add it first (designate_new_vtype)")

    matches = VEHICLE.findall(text)
    cars = sorted({car_key(m[1]) for m in matches})
    rng = random.Random(args.seed)
    evs = set(rng.sample(cars, round(len(cars) * args.share)))

    def retype(m):
        new = "electric_vehicle" if car_key(m.group(2)) in evs else "default"
        return m.group(1) + new + m.group(4)

    out, n = VEHICLE.subn(retype, text)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(out)
    ev_trips = sum(1 for m in matches if car_key(m[1]) in evs)
    print(f"{len(cars)} cars, {len(evs)} EVs ({len(evs) / len(cars):.1%}); "
          f"{n} trips checked, {ev_trips} EV trips ({ev_trips / len(matches):.1%}). Wrote {args.out}")


if __name__ == "__main__":
    main()
