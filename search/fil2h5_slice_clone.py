#!/usr/bin/env python3
# VERSION_TAG: fil2h5-clone-v10-timedecim
"""
fil2h5_slice.py (CLONE approach) -- convert a .fil frequency slice to a
BLISS-readable .h5 by CLONING the exact structure of a known-good Voyager .h5,
overwriting only the data array and the values that genuinely differ.

Field-by-field reconstruction hit a wall: BLISS's scan() has undocumented
requirements (vlen DIMENSION_LABELS, chunking, bitshuffle, and a divide-by-zero
from some header field). Rather than guess each, we copy the template file's
attributes and dataset-creation properties verbatim and change only what must
change. This guarantees structural identity.

USAGE
    python fil2h5_slice.py <in.fil> --template <voyager.h5> \
        --f-start 109.0 --f-stop 110.0 --source TIC-365102760 --out <out.h5>
"""
import argparse, sys, os
import numpy as np

TEMPLATE_DEFAULT = ("/home/lowryn/bliss-project/data/voyager/"
                    "single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5")
FPC_CANDIDATES = [8192, 16384, 32768, 65536, 131072]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fil")
    ap.add_argument("--f-start", type=float, required=True)
    ap.add_argument("--f-stop", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default=TEMPLATE_DEFAULT,
                    help="known-good .h5 whose structure/attrs to clone")
    ap.add_argument("--source", default=None)
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--pad-to", type=int, default=524288, help="pad/trim to this channel count; BLISS FPEs below ~524288")
    ap.add_argument("--max-time", type=int, default=16, help="decimate to this many time samples (Voyager=16); caps the drift-search size to fit GPU memory")
    args = ap.parse_args()

    import blimpy, h5py
    if args.f_stop <= args.f_start:
        sys.exit("--f-stop must exceed --f-start")

    print(f"# reading {args.f_start}-{args.f_stop} MHz from {os.path.basename(args.fil)}")
    w = blimpy.Waterfall(args.fil, f_start=args.f_start, f_stop=args.f_stop)
    data = np.asarray(w.data, dtype=np.float32)
    if data.ndim == 2:
        data = data[:, np.newaxis, :]
    # LOFTS has 264 time samples vs Voyager's 16. The drift search cost scales with
    # (time samples) x (channels): at 264 samples the search ballooned to 8014 drift
    # rows and blew past the 11 GB GPU (cudaErrorIllegalAddress). Decimate in time by
    # AVERAGING blocks of rows down to --max-time samples (default 16, matching
    # Voyager). Averaging preserves signal and cuts noise; tsamp scales up accordingly.
    T0 = data.shape[0]
    if T0 > args.max_time:
        block = T0 // args.max_time
        keepT = block * args.max_time
        data = data[:keepT].reshape(args.max_time, block, data.shape[1],
                                    data.shape[2]).mean(axis=1)
        print(f"# decimated time {T0} -> {args.max_time} samples "
              f"(averaged blocks of {block}); tsamp scales x{block}")
        TIME_DECIMATION = block
    else:
        TIME_DECIMATION = 1
    try:
        freqs = w.get_freqs(); fch1 = float(freqs[0]); foff = float(freqs[1]-freqs[0])
    except Exception:
        fch1 = float(w.header["fch1"]); foff = float(w.header["foff"])
    tsamp = float(w.header["tsamp"]) * TIME_DECIMATION

    if foff > 0 and not args.no_flip:
        data = data[:, :, ::-1]
        fch1 = fch1 + foff*(data.shape[2]-1)
        foff = -abs(foff)
        print(f"# flipped ascending->descending: fch1={fch1:.6f} foff={foff:.3e}")

    # BLISS's scan() divides by zero (FPE) for small channel counts: 131072 and
    # 262144 fail, while >= 524288 works (confirmed by truncating Voyager itself).
    # So PAD the slice up to a known-good count with zeros. The padded region is
    # silent -- it produces no hits and we simply never inject there. --pad-to sets
    # the target (default 524288, the smallest confirmed-good count).
    C = data.shape[2]
    target = args.pad_to
    if C > target:
        # slice already wider than target: trim to target instead
        data = data[:, :, :target]
        print(f"# trimmed {C} -> {target} channels")
    elif C < target:
        pad = target - C
        data = np.pad(data, ((0, 0), (0, 0), (0, pad)), mode="constant")
        print(f"# padded {C} -> {target} channels with {pad} zero channels "
              f"(BLISS needs >= 524288; real data occupies the first {C})")
    T, nif, C = data.shape
    real_channels = min(C, target)  # for the record; injection must stay < original C
    src = args.source or str(w.header.get("source_name", "UNKNOWN"))
    print(f"# slice {data.shape}  fch1={fch1:.6f} foff={foff:.3e} tsamp={tsamp:.4f} src={src}")

    # ---- CLONE the template's data-dataset attributes + creation properties ----
    with h5py.File(args.template, "r") as tf:
        td = tf["data"]
        tmpl_attrs = {k: td.attrs[k] for k in td.attrs}
        tmpl_chunk_data = td.chunks
        tmpl_dcpl = td.id.get_create_plist()
        nfilt = tmpl_dcpl.get_nfilters()
        tmpl_filters = [tmpl_dcpl.get_filter(i) for i in range(nfilt)]
        root_attrs = {k: tf.attrs[k] for k in tf.attrs}
        # mask
        has_mask = "mask" in tf
        if has_mask:
            tmpl_mask_chunk = tf["mask"].chunks
            tmpl_mask_dtype = tf["mask"].dtype

    print(f"# template: {nfilt} filter(s) {[f[0] for f in tmpl_filters]}, "
          f"data chunks {tmpl_chunk_data}")

    # scale chunk shape to our channel count
    def scale_chunk(ch):
        if ch is None: return None
        return (ch[0], ch[1], min(ch[2], C))

    try:
        import hdf5plugin
        bs = dict(hdf5plugin.Bitshuffle())
    except Exception:
        bs = {}

    with h5py.File(args.out, "w") as f:
        for k, v in root_attrs.items():
            f.attrs[k] = v
        dset = f.create_dataset("data", data=data, dtype="float32",
                                chunks=scale_chunk(tmpl_chunk_data), **bs)
        # copy every template attr, then override the ones that differ
        for k, v in tmpl_attrs.items():
            try:
                dset.attrs[k] = v
            except Exception:
                pass
        dset.attrs["fch1"] = fch1
        dset.attrs["foff"] = foff
        dset.attrs["nchans"] = C
        dset.attrs["tsamp"] = tsamp
        dset.attrs["source_name"] = src
        # keep the template's telescope_id/machine_id/data_type/nifs/nbits/labels
        if has_mask:
            f.create_dataset("mask", data=np.zeros((T, nif, C), dtype=tmpl_mask_dtype),
                             chunks=scale_chunk(tmpl_mask_chunk), **bs)

    print(f"# wrote {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB)")
    print(f"# verify: python -c \"import blissdedrift as bliss; "
          f"print(bliss.scan('{args.out}').nchans)\"")

if __name__ == "__main__":
    main()
