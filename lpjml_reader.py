

import os
import struct
import numpy as np


def has_h43(path):
    name = os.path.basename(path).lower()
    return ("h43" in name) and ("noh" not in name)

def read_header(f):
    title = f.read(7).decode("ascii", errors="ignore").rstrip("\x00").strip()
    xx, order, firstyear, nyear, firstcell, ncell, nbands = struct.unpack("<7i", f.read(7*4))
    cellsize, scalar = struct.unpack("<2f", f.read(2*4))
    return dict(
        title=title,
        xx=xx,
        order=order,
        firstyear=firstyear,
        nyear=nyear,
        firstcell=firstcell,
        ncell=ncell,
        nbands=nbands,
        cellsize=cellsize,
        scalar=scalar,
    )


def read_grid(path):
    with open(path, "rb") as f:
        h = read_header(f)  
        ncell = h["ncell"]
        data = np.frombuffer(f.read(2 * ncell * 2), dtype="<i2").astype(np.float64)
        data /= 100.0
        lon = data[0::2]
        lat = data[1::2]
    return lon, lat, h


def read_clim(path, temp_override=False):
    with open(path, "rb") as f:
        h = read_header(f) 
        ncell = h["ncell"]
        nyear = h["nyear"]
        nbands = 12  
        arr = np.frombuffer(f.read(nbands * ncell * nyear * 2), dtype="<i2").astype(np.float64)
        arr = arr.reshape((nyear, ncell, nbands)).transpose(2, 1, 0)
        scale = 0.1 if temp_override else h["scalar"]
        if scale is None or scale == 0:
            scale = 1.0
        arr *= scale
    years = np.arange(h["firstyear"], h["firstyear"] + nyear, dtype=int)
    months = np.arange(1, 13, dtype=int)
    return arr, years, months, h  # arr shape = (12, ncell, nyear)


def read_cft(path):
    with open(path, "rb") as f:
        h = read_header(f)  
        ncell = h["ncell"]
        nyear = h["nyear"]
        nbands = 52  # on force 52
        arr = np.frombuffer(f.read(nbands * ncell * nyear * 2), dtype="<i2").astype(np.float32)
        arr = arr.reshape((nyear, ncell, nbands)).transpose(2, 1, 0)
        scale = h["scalar"] if h["scalar"] else 1.0
        arr *= scale
    years = np.arange(h["firstyear"], h["firstyear"] + nyear, dtype=int)
    return arr, years, h 


def read_drainage(path):
    with open(path, "rb") as f:
        h = read_header(f)  
        ncell = h["ncell"]
        raw = np.frombuffer(f.read(ncell * 2 * 4), dtype="<i4")
        drain = (raw[0::2] + 1).astype(np.int64)  
        dist  = raw[1::2].astype(np.int64)
    return drain, dist, h


def read_cow_reg(path):
    with open(path, "rb") as f:
        h = read_header(f)  
        ncell = h["ncell"]
        raw = np.frombuffer(f.read(ncell * 2 * 2), dtype="<i2")
        cow = raw[0::2].astype(np.int64)
        reg = raw[1::2].astype(np.int64)
    return cow, reg, h


def read_soil_noh(path):
    with open(path, "rb") as f:
        soil = np.frombuffer(f.read(), dtype=np.int8)
    return soil


def read_lakes_noh(path):
    with open(path, "rb") as f:
        lakes_pct = np.frombuffer(f.read(), dtype=np.int8)
    return lakes_pct


def read_neighb(path):
    with open(path, "rb") as f:
        h = read_header(f)  
        ncell = h["ncell"]
        neighb = np.frombuffer(f.read(ncell * 4), dtype="<i4")
    return neighb, h


def read_ww(path):
    with open(path, "rb") as f:
        h = read_header(f)
        ncell = h["ncell"]
        nyear = h["nyear"]
        arr = np.frombuffer(f.read(ncell * nyear * 4), dtype="<i4").astype(np.float64)
        arr = arr.reshape((nyear, ncell)).transpose(1,0)
        scale = h["scalar"] if h["scalar"] else 1.0
        arr = (arr * scale) / 1_000_000.0  # tX/cell/day
    years = np.arange(h["firstyear"], h["firstyear"] + nyear, dtype=int)
    return arr, years, h  # (ncell, nyear)



def read_fert(path):
    with open(path, "rb") as f:
        h = read_header(f) 
        ncell = h["ncell"]
        nyear = h["nyear"]
        arr = np.frombuffer(f.read(ncell * nyear * 4), dtype="<i4").astype(np.float64)
        arr = arr.reshape((nyear, ncell)).transpose(1,0)
        scale = h["scalar"] if h["scalar"] else 1.0
        arr *= scale
    years = np.arange(h["firstyear"], h["firstyear"] + nyear, dtype=int)
    return arr, years, h


def read_sedac(path):
    with open(path, "rb") as f:
        h = read_header(f)  # "LPJNSed" / etc.
        ncell = h["ncell"]
        arr = np.frombuffer(f.read(ncell * 4), dtype="<i4").astype(np.float64)
        scale = h["scalar"] if h["scalar"] else 1.0
        arr *= scale
    return arr, h  # (ncell,)


def read_manure(path):
    with open(path, "rb") as f:
        h = read_header(f)  # "LPJManN"
        ncell = h["ncell"]
        nyear = h["nyear"]
        arr = np.frombuffer(f.read(ncell * nyear * 4), dtype="<i4").astype(np.float64)
        arr = arr.reshape((nyear, ncell)).transpose(1,0)
        scale = h["scalar"] if h["scalar"] else 1.0
        arr = (arr * scale) / 1_000_000.0
    years = np.arange(h["firstyear"], h["firstyear"] + nyear, dtype=int)
    return arr, years, h

def pix(lon, lat, lonp, latp):
    tol = 1.0/24.0
    idx = np.where((lon < lonp + tol) & (lon > lonp - tol) &
                   (lat < latp + tol) & (lat > latp - tol))[0]
    return int(idx[0]) if len(idx) else -1


if __name__ == "__main__":
    base = r"C:/Users/nbourg/Desktop/Septembre/FirstData/Rhone"

    # GRID
    lon, lat, hgrid = read_grid(os.path.join(base, "Rhone.grid.1573p_h43.bin"))
    print("GRID:", hgrid["title"], hgrid["ncell"], hgrid["nbands"], hgrid["cellsize"], hgrid["scalar"])

    # CLIM (wet par ex.)
    # clim, years, months, hclim = read_clim(os.path.join(base, "Rhone.wet.1573p_1901-2009_h43.clm"))
    # print("CLIM shape:", clim.shape, "years:", years[0], "->", years[-1])

    # CFT
    # cft, years_cft, hcft = read_cft(os.path.join(base, "Rhone.cft.1573p_1700-2010_h43.bin"))
    # print("CFT shape:", cft.shape, "years:", years_cft[0], "->", years_cft[-1])
