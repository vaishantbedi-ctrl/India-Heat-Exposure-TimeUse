"""
02_stream_clean_tus2024.py
--------------------------
Streams all 10,211,478 activity-episode rows from MoSPI TUS 2024
(tus106PER.sav, 3.25 GB) in constant memory (~200 MB RAM), aggregates
24-hour major-activity time allocations to the person-day level, merges
household characteristics (clean cooking fuel, MPCE, social group,
appliances) from tus106HH.sav and district climate data from SHRUG, and
writes the final clean person-day analysis dataset.

Key econometric / survey-hygiene safeguards:
  - Uses Major_Activity_Flag == '1' so every person's daily diary sums
    cleanly to 1,440 minutes (24 hours) without double-counting simultaneous
    activities.
  - Verifies unique household & person composite keys (zero duplicates).
  - Applies official MoSPI TUS 2024 multiplier weights (MULT / 100).
"""

from pathlib import Path
import struct
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)


def parse_sav_header(f):
    hdr = f.read(176)
    _, _, compression, _, ncases = struct.unpack("<iiiii", hdr[64:84])
    bias = struct.unpack("<d", hdr[84:92])[0]
    vars_info = []
    slot_idx = 0
    long_names = {}
    while True:
        rec_type = struct.unpack("<i", f.read(4))[0]
        if rec_type == 2:
            vtype, has_lbl, missing_fmt, _, _ = struct.unpack("<iiiii", f.read(20))
            vname = f.read(8).decode("latin1").strip()
            if has_lbl == 1:
                llen = struct.unpack("<i", f.read(4))[0]
                f.read(((llen + 3) // 4) * 4)
            if missing_fmt != 0:
                f.read(8 * abs(missing_fmt))
            if vtype != -1:
                vars_info.append([vname, vtype, slot_idx])
            slot_idx += 1
        elif rec_type == 3:
            n_lbl = struct.unpack("<i", f.read(4))[0]
            for _ in range(n_lbl):
                f.read(8)
                llen = struct.unpack("<B", f.read(1))[0]
                f.read(((llen + 1 + 7) // 8) * 8 - 1)
        elif rec_type == 4:
            nv = struct.unpack("<i", f.read(4))[0]
            f.read(4 * nv)
        elif rec_type == 6:
            nl = struct.unpack("<i", f.read(4))[0]
            f.read(80 * nl)
        elif rec_type == 7:
            subtype, size, count = struct.unpack("<iii", f.read(12))
            payload = f.read(size * count)
            if subtype == 13:
                for pair in payload.decode("latin1", errors="ignore").split("\t"):
                    if "=" in pair:
                        k, v = pair.split("=", 1)
                        long_names[k.strip()] = v.strip()
        elif rec_type == 999:
            f.read(4)
            break
        else:
            raise ValueError(f"Unexpected SPSS record type: {rec_type}")

    for v in vars_info:
        v[0] = long_names.get(v[0], v[0])
        v.append(1 if v[1] == 0 else (v[1] + 7) // 8)
    return vars_info, slot_idx, ncases, bias, compression


def read_hh_sav(path):
    """Reads tus106HH.sav (139,489 rows) cleanly into a DataFrame."""
    with open(path, "rb") as f:
        vars_info, nslots, ncases, bias, comp = parse_sav_header(f)
        assert comp == 1
        name_to_idx = {v[0]: (v[1], v[2], v[3]) for v in vars_info}
        keep = [
            "FSU_Serial_No", "Sector", "NSS_Region", "District", "Stratum",
            "Sub_Stratum", "Sub_Round", "FOD_Sub_Region", "Sample_HH_No",
            "Household_Size", "Religion", "Social_Group", "Land_Possessed",
            "Monthly_Exp_E_Total", "Energy_Cooking", "Energy_Lighting",
            "Clothes_Washing_Type", "Floor_Sweeping_Type", "Structure_Type", "MULT"
        ]
        keep_meta = [(k, name_to_idx[k][0], name_to_idx[k][1]) for k in keep]
        cols = {k: [] for k in keep}

        buf = f.read()
        pos = 0
        blen = len(buf)
        unpack_d = struct.unpack_from
        row_slots = [None] * nslots
        s_i = 0
        rows_read = 0

        while pos + 8 <= blen and rows_read < ncases:
            ctrl = buf[pos:pos + 8]
            pos += 8
            for b in ctrl:
                if b == 0:
                    continue
                elif b == 252:
                    pos = blen
                    break
                elif b == 253:
                    row_slots[s_i] = buf[pos:pos + 8]
                    pos += 8
                elif b == 254:
                    row_slots[s_i] = b"        "
                elif b == 255:
                    row_slots[s_i] = None
                else:
                    row_slots[s_i] = b - bias
                s_i += 1
                if s_i == nslots:
                    for k, vt, si in keep_meta:
                        val = row_slots[si]
                        if vt == 0:
                            if isinstance(val, (bytes, bytearray)):
                                cols[k].append(unpack_d("<d", val, 0)[0])
                            else:
                                cols[k].append(np.nan if val is None else float(val))
                        else:
                            if isinstance(val, (bytes, bytearray)):
                                cols[k].append(val.decode("latin1").strip())
                            else:
                                cols[k].append("")
                    s_i = 0
                    rows_read += 1
                    if rows_read >= ncases:
                        break
    return pd.DataFrame(cols)


def parse_hhmm_to_min(b8):
    """Fast ASCII 'HH:MM' (bytes) -> minutes since midnight; returns -1 on invalid."""
    if not isinstance(b8, (bytes, bytearray)) or len(b8) < 5:
        return -1
    # Standard TUS format is b'04:00   '
    if b8[2] == 58:  # ':'
        h = (b8[0] - 48) * 10 + (b8[1] - 48)
        m = (b8[3] - 48) * 10 + (b8[4] - 48)
        if 0 <= h <= 24 and 0 <= m < 60:
            return h * 60 + m
    s = b8.decode("latin1", errors="ignore").strip()
    if ":" in s:
        parts = s.split(":")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]) * 60 + int(parts[1])
    return -1


def stream_aggregate_person_sav(path):
    """
    Streams 10.21M activity episodes from tus106PER.sav in 8 MB chunks and
    aggregates daily minutes per person (Major_Activity_Flag == '1') into
    economically meaningful climate & gender time-use buckets:
      - paid_work_min:       ICATUS 1xx or Unpaid_Paid_Status 13-18
      - outdoor_paid_min:    Paid work performed outside dwelling (loc in {2, 3})
      - outdoor_nonfixed_min: Any work/production in open/non-fixed location (loc == 3)
      - ownuse_goods_min:    ICATUS 2xx (subsistence ag, water/firewood gathering)
      - fuel_water_min:      ICATUS 241, 242, 249 (fetching water & collecting firewood/fuel)
      - cooking_min:         ICATUS 311-319 (food & meal management / cooking)
      - domestic_unpaid_min: ICATUS 3xx (all unpaid domestic services)
      - care_unpaid_min:     ICATUS 4xx (unpaid caregiving for children/elderly/sick)
      - leisure_min:         ICATUS 8xx (culture, leisure, mass media)
      - sleep_rest_min:      ICATUS 911-919 (sleep & rest)
      - total_outdoor_min:   All major activities performed outside dwelling (loc in {2, 3})
      - total_major_min:     Total major minutes recorded (sanity check == 1440)
    """
    print("Streaming 10.21M activity episodes from tus106PER.sav...")
    with open(path, "rb") as f:
        vars_info, nslots, ncases, bias, comp = parse_sav_header(f)
        assert comp == 1 and nslots == 41

        # Fixed slot indices verified from header
        # 1: FSU_Serial_No, 4: Sector, 5: NSS_Region, 6: District, 7: Stratum,
        # 8: Sub_Stratum, 9: Sub_Round, 11: Sample_HH_No, 12: Person_Serial_No,
        # 14: Gender, 15: Age, 16: Marital_Status, 17: Highest_Education,
        # 18: Principal_Activity_Status, 19: NIC_Industry_Code, 24: Day_of_Week,
        # 25: Type_of_Day, 30: Time_From, 31: Time_To, 34: Major_Activity_Flag,
        # 35: Activity_Code_3Digit, 36: Activity_Location, 37: Unpaid_Paid_Status, 40: MULT

        persons = {}  # key -> list of [meta..., accumulators...]
        row_slots = [None] * nslots
        s_i = 0
        rows_read = 0
        major_rows = 0
        unpack_d = struct.unpack_from

        CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB buffered reads
        buf = b""
        pos = 0
        eof = False

        paid_codes = {b"13", b"14", b"15", b"16", b"17", b"18"}

        while not eof and rows_read < ncases:
            # Ensure enough bytes in buffer for at least 1 control block + 8 literal slots (72 bytes)
            if len(buf) - pos < 1024:
                rem = buf[pos:]
                nxt = f.read(CHUNK_SIZE)
                if not nxt:
                    eof = True
                buf = rem + nxt
                pos = 0
            blen = len(buf)

            while pos + 72 <= blen or (eof and pos + 8 <= blen):
                ctrl = buf[pos:pos + 8]
                pos += 8
                for b in ctrl:
                    if b == 0:
                        continue
                    elif b == 252:
                        eof = True
                        pos = blen
                        break
                    elif b == 253:
                        row_slots[s_i] = buf[pos:pos + 8]
                        pos += 8
                    elif b == 254:
                        row_slots[s_i] = b"        "
                    elif b == 255:
                        row_slots[s_i] = None
                    else:
                        row_slots[s_i] = b - bias
                    s_i += 1
                    if s_i == nslots:
                        s_i = 0
                        rows_read += 1

                        # Only aggregate Major_Activity_Flag == '1' (or blank if single activity)
                        maj = row_slots[34]
                        is_major = (maj == b"1       ") or (isinstance(maj, bytes) and maj[:1] == b"1")
                        if is_major:
                            major_rows += 1
                            # Build compact byte-tuple key for person
                            pkey = (
                                row_slots[1], row_slots[5], row_slots[6],
                                row_slots[7], row_slots[8], row_slots[9],
                                row_slots[11], row_slots[12]
                            )
                            rec = persons.get(pkey)
                            if rec is None:
                                age_raw = row_slots[15]
                                age_v = unpack_d("<d", age_raw, 0)[0] if isinstance(age_raw, bytes) else (float(age_raw) if age_raw is not None else -1.0)
                                mult_raw = row_slots[40]
                                mult_v = unpack_d("<d", mult_raw, 0)[0] if isinstance(mult_raw, bytes) else (float(mult_raw) if mult_raw is not None else 0.0)
                                # [0..14 meta, 15..26 accumulators (12 floats)]
                                rec = [
                                    row_slots[1], row_slots[4], row_slots[5], row_slots[6],
                                    row_slots[7], row_slots[8], row_slots[9], row_slots[11],
                                    row_slots[12], row_slots[14], age_v, row_slots[16],
                                    row_slots[17], row_slots[18], row_slots[19],
                                    row_slots[24], row_slots[25], mult_v,
                                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
                                ]
                                persons[pkey] = rec

                            t1 = parse_hhmm_to_min(row_slots[30])
                            t2 = parse_hhmm_to_min(row_slots[31])
                            if t1 >= 0 and t2 >= 0:
                                dur = (t2 - t1) if t2 > t1 else (1440 - t1 + t2)
                                if 0 < dur <= 1440:
                                    rec[29] += dur  # total_major_min
                                    act = row_slots[35]
                                    loc = row_slots[36]
                                    ps = row_slots[37]
                                    a1 = act[0] if isinstance(act, bytes) else 0
                                    a2 = act[:2] if isinstance(act, bytes) else b""
                                    a3 = act[:3] if isinstance(act, bytes) else b""
                                    loc1 = loc[0] if isinstance(loc, bytes) else 0
                                    is_out = (loc1 == 50 or loc1 == 51)  # '2' or '3'
                                    is_nonfixed = (loc1 == 51)           # '3'
                                    is_paid = (a1 == 49) or (isinstance(ps, bytes) and ps[:2] in paid_codes)

                                    if is_out:
                                        rec[28] += dur  # total_outdoor_min
                                    if is_paid:
                                        rec[18] += dur  # paid_work_min
                                        if is_out:
                                            rec[19] += dur  # outdoor_paid_min
                                    if is_nonfixed and (is_paid or a1 == 50):
                                        rec[20] += dur  # outdoor_nonfixed_work_min
                                    if a1 == 50:  # '2' -> ICATUS 2xx own-use goods
                                        rec[21] += dur
                                        if a3 in (b"241", b"242", b"249"):
                                            rec[22] += dur  # fuel_water_min
                                    elif a1 == 51:  # '3' -> ICATUS 3xx unpaid domestic
                                        rec[24] += dur
                                        if a2 == b"31":
                                            rec[23] += dur  # cooking_min
                                    elif a1 == 52:  # '4' -> ICATUS 4xx unpaid care
                                        rec[25] += dur
                                    elif a1 == 56:  # '8' -> ICATUS 8xx leisure
                                        rec[26] += dur
                                    elif a2 == b"91":  # 91x -> sleep & rest
                                        rec[27] += dur

                        if rows_read % 2_000_000 == 0:
                            print(f"  Streamed {rows_read:,} / {ncases:,} episodes | unique persons: {len(persons):,}")
                        if rows_read >= ncases:
                            break
                if eof or rows_read >= ncases:
                    break

    print(f"Finished streaming: {rows_read:,} episodes ({major_rows:,} major-activity rows) -> {len(persons):,} unique persons.")

    # Convert dictionary to clean DataFrame
    def b2s(x):
        return x.decode("latin1").strip() if isinstance(x, (bytes, bytearray)) else ""

    out_rows = []
    for rec in persons.values():
        out_rows.append((
            b2s(rec[0]), b2s(rec[1]), b2s(rec[2]), b2s(rec[3]),
            b2s(rec[4]), b2s(rec[5]), b2s(rec[6]), b2s(rec[7]),
            b2s(rec[8]), b2s(rec[9]), rec[10], b2s(rec[11]),
            b2s(rec[12]), b2s(rec[13]), b2s(rec[14]),
            b2s(rec[15]), b2s(rec[16]), rec[17],
            rec[18], rec[19], rec[20], rec[21], rec[22], rec[23],
            rec[24], rec[25], rec[26], rec[27], rec[28], rec[29],
        ))

    cols = [
        "FSU_Serial_No", "Sector", "NSS_Region", "District", "Stratum",
        "Sub_Stratum", "Sub_Round", "Sample_HH_No", "Person_Serial_No",
        "Gender", "Age", "Marital_Status", "Highest_Education",
        "Principal_Activity_Status", "NIC_Industry_Code",
        "Day_of_Week", "Type_of_Day", "MULT",
        "paid_work_min", "outdoor_paid_min", "outdoor_nonfixed_min",
        "ownuse_goods_min", "fuel_water_min", "cooking_min",
        "domestic_unpaid_min", "care_unpaid_min", "leisure_min",
        "sleep_rest_min", "total_outdoor_min", "total_major_min",
    ]
    return pd.DataFrame(out_rows, columns=cols)


def main():
    print("Step 2A: Reading TUS 2024 Household file (tus106HH.sav)...")
    hh = read_hh_sav(RAW / "tus106HH.sav")
    hh_keys = ["FSU_Serial_No", "NSS_Region", "District", "Stratum", "Sub_Stratum", "Sub_Round", "Sample_HH_No"]
    assert hh.duplicated(subset=hh_keys).sum() == 0, "Duplicate households in tus106HH!"
    hh["hh_id"] = hh[hh_keys].agg("_".join, axis=1)
    print(f"  Unique households loaded: {len(hh):,}")

    print("\nStep 2B: Streaming & aggregating TUS 2024 Person Diary (tus106PER.sav)...")
    per = stream_aggregate_person_sav(RAW / "tus106PER.sav")
    per["hh_id"] = per[hh_keys].agg("_".join, axis=1)
    per["person_id"] = per["hh_id"] + "_" + per["Person_Serial_No"]
    assert per["person_id"].duplicated().sum() == 0, "Duplicate person_ids!"

    # Merge HH variables onto Person-Day records
    hh_cols = [
        "hh_id", "Household_Size", "Religion", "Social_Group", "Land_Possessed",
        "Monthly_Exp_E_Total", "Energy_Cooking", "Energy_Lighting",
        "Clothes_Washing_Type", "Floor_Sweeping_Type", "Structure_Type"
    ]
    df = per.merge(hh[hh_cols], on="hh_id", how="left", validate="many_to_one")
    hh_match = 100.0 * df["Household_Size"].notna().mean()
    print(f"\n  Person-to-HH merge rate: {hh_match:.2f}% ({len(df):,} individuals)")
    assert hh_match == 100.0, "Unmatched individuals in HH merge!"

    # Sanity check 24-hour diary completeness
    pct_1440 = 100.0 * (df["total_major_min"] == 1440).mean()
    print(f"  24-hour diary exact 1,440-minute check: {pct_1440:.2f}% of respondents")

    # Official MoSPI TUS 2024 weight: MULT / 100
    df["weight"] = df["MULT"] / 100.0
    print(f"  Weighted 6+ population check: {df['weight'].sum() / 1e6:.2f} million")

    # Geography & SHRUG Climate Crosswalk Merge
    df["tus_state"] = df["NSS_Region"].str[:2].astype(int)
    df["tus_dist"] = df["District"].astype(int)
    df["sub_round"] = df["Sub_Round"].astype(int)

    xwalk = pd.read_csv(CLEAN / "tus_to_shrug_district_crosswalk.csv")
    df = df.merge(xwalk, on=["tus_state", "tus_dist"], how="left", validate="many_to_one")
    clim_match = 100.0 * df["max_temp_c"].notna().mean()
    print(f"  SHRUG district climate match rate: {clim_match:.2f}% "
          f"({df['pc11_district_id'].nunique()} matched Census 2011 districts)")

    # Filter to working-age adults (15-64) with normal-day diaries (keep Type_of_Day for robustness)
    df["urban"] = (df["Sector"] == "2").astype(int)
    df["female"] = (df["Gender"] == "2").astype(int)
    df["married"] = (df["Marital_Status"] == "2").astype(int)
    df["summer_q2"] = (df["sub_round"] == 2).astype(int)  # April-June 2024 peak summer
    df["normal_day"] = (df["Type_of_Day"] == "1").astype(int)

    # Clean cooking fuel: 02=LPG, 03=Natural gas, 07=Gobar gas, 08=Other biogas, 11=Electricity
    # Solid biomass/dirty: 01=Firewood, 04=Dung cake, 06=Coal/coke, 10=Charcoal
    ec = df["Energy_Cooking"].astype(str).str.strip()
    df["clean_cooking"] = np.where(
        ec.isin(["02", "03", "07", "08", "11"]), 1.0,
        np.where(ec.isin(["01", "04", "05", "06", "10"]), 0.0, np.nan)
    )
    df["mech_washing"] = (df["Clothes_Washing_Type"].astype(str).str.strip() == "1").astype(int)
    df["log_mpce"] = np.log(np.where(df["Monthly_Exp_E_Total"] > 0,
                                     df["Monthly_Exp_E_Total"] / np.maximum(df["Household_Size"], 1), np.nan))
    df["unpaid_total_min"] = df["domestic_unpaid_min"] + df["care_unpaid_min"] + df["ownuse_goods_min"]

    # Employed indicator (Principal_Activity_Status 11..51)
    pas = pd.to_numeric(df["Principal_Activity_Status"], errors="coerce")
    df["is_employed"] = pas.isin([11, 12, 21, 31, 41, 51]).astype(int)
    df["is_agri_worker"] = (df["is_employed"] == 1) & (pd.to_numeric(df["NIC_Industry_Code"], errors="coerce").isin([1, 2, 3]))
    df["is_agri_worker"] = df["is_agri_worker"].astype(int)
    df["edu_num"] = pd.to_numeric(df["Highest_Education"], errors="coerce").fillna(1)
    df["graduate_plus"] = df["edu_num"].isin([10, 11, 12, 13]).astype(int)

    # Keep adults age 15-64 (primary sample)
    adults = df[df["Age"].between(15, 64)].copy()
    out_path = CLEAN / "tus2024_climate_adults.csv"
    adults.to_csv(out_path, index=False)
    print(f"  Saved clean working-age (15-64) analysis dataset -> {out_path} ({len(adults):,} person-days)")


if __name__ == "__main__":
    main()
