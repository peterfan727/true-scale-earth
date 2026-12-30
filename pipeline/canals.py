# True Scale Earth, © 2026 Isaiah Macadam and contributors. AGPL-3.0-or-later with additional terms: LICENSE-EXCEPTION.md
"""Canals and drains that lie open between streets. On low land behind a dyke their bed lies below the sea. Without water of their own they were
dry trenches there, and whoever rode down the bank fell out of the map. The map often outlines only a part of one, so the bed that the scan shows
beside the mapped line counts too. Below a street a canal runs through a pipe: the street stays whole."""
import numpy as np
import shapely
import banks
from common import CFG
from raster import burn

KINDS = ("canal", "drain", "ditch")
LEVEL = .35           # m above sea_level at which the game draws the sea: what lies lower is under water
REACH, LEAST = 9, 60  # m from the mapped line that may belong to the bed; m2 of the smallest piece


def open_water(water, ground, road, corner):
    """[mapped canal] -> the same as fields of water, cut where a street crosses. `ground`: 1 m grid whose first corner is `corner`."""
    if not water: return []
    near = shapely.union_all([shapely.make_valid(r["geometry"]).buffer(REACH) for r in water]); bed = burn([near], 1.0) & (np.asarray(ground) < CFG["sea_level"] + LEVEL)
    drawn = [shapely.make_valid(r["geometry"]) for r in water if r["geometry"].geom_type.endswith("Polygon")]
    all_ = shapely.union_all([*drawn, *banks.outlines(bed, *corner)]).buffer(.6).buffer(-.6).difference(road.buffer(1.5)).buffer(-.6).buffer(.6).simplify(.1)
    return [{**water[0], "class": "canal", "geometry": p} for p in shapely.get_parts(all_) if p.geom_type == "Polygon" and p.area > LEAST]
