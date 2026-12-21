"""Tools for PCE benchmark."""

from __future__ import annotations
# XTB_671 = "xtb"
XTB_671 = "/home/ryanlin/xtb-6.3.3/bin/xtb"
import inspect
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

import rdkit
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem import AllChem as Chem
from rdkit.Chem import RDConfig

from .utils import run_command

# Import SAScore
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer


# Surrogate model for Jsc
def gaussian(x, A, B):
    return A * np.exp(-(x**2) / B)


def get_properties(
    smile: str, verbose: bool = False, n_procs: int = 16, scratch: str = "/tmp"
):
    """Return fitness functions for the design of OPV molecules.

    :param smile: `str` representing molecule
    :param verbose: `bool` turn on print statements for debugging
    :param scratch: `str` temporary directory
    :returns:
        - dipm - `float` dipole moment
        - gap - `float` homo lumo gap
        - lumo - `float` lumo energy
        - combined - `float` combined objective (HL_gap - LUMO + dipole moment)
        - pce_pcbm_sas - `float` PCE PCBM minus SAS
        - pce_pcdtbt_sas - `float` PCE PCDTBT minus SAS
    """

    # 優先選擇 PBS Job File 設定的高速暫存目錄
    scratch_env = os.environ.get("TARTARUS_SCRATCH")
    if scratch_env:
        scratch = scratch_env

    # Create and switch to temporary directory
    owd = Path.cwd()
    scratch_path = Path(scratch)
    scratch_path.mkdir(parents=True, exist_ok=True)
    tmp_dir = tempfile.TemporaryDirectory(dir=scratch_path)

    try:
        os.chdir(tmp_dir.name)

        # Create mol object
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            return None, None, None, None, None, None

        # 先計算純重原子的 SAScore
        sas = sascorer.calculateScore(mol)

        # 再加氫供 3D 結構與量子化學計算使用
        mol = Chem.AddHs(mol)
        charge = Chem.rdmolops.GetFormalCharge(mol)
        atom_number = mol.GetNumAtoms()

  

        with open("test.smi", "w") as f:
            f.writelines([smile])

        system = lambda x: run_command(x, verbose)

        # Prepare the input file:
        system("obabel test.smi --gen3D -O test.xyz > /dev/null 2>&1")

        # Run the preliminary xtb:
        command_pre = f"CHARGE={charge}; {XTB_671} test.xyz --gfn 0 --opt normal -c $CHARGE --iterations 4000 > /dev/null 2>&1"
        
        system(command_pre)
        system("rm -f ./gfnff_charges ./gfnff_topo")

        # 確定預優化結構檔案存在
        init_xyz = (
            "xtbopt.xyz"
            if os.path.exists("xtbopt.xyz") and os.path.getsize("xtbopt.xyz") > 0
            else "test.xyz"
        )

        # Run crest conformer ensemble (-T 帶入平行核心數加速)
        # command_crest = (
        #     "CHARGE={};crest {} -gff -mquick -chrg $CHARGE --noreftopo -T {} > /dev/null 2>&1".format(
        #         charge, init_xyz, n_procs
        #     )
        # )
        command_crest = (
            "export PATH=/home/ryanlin/xtb-6.3.3/bin:$PATH; "
            "CHARGE={};crest {} -gff -mquick -chrg $CHARGE --noreftopo -T {} > /dev/null 2>&1".format(
                charge, init_xyz, n_procs
            )
        )
        system(command_crest)
        system("rm -f ./gfnff_charges ./gfnff_topo")

        # 截取最佳構象；若 CREST 失敗則採用 Fallback 防禦機制
        system(
            "head -n {} crest_conformers.xyz > crest_best.xyz 2>/dev/null".format(
                atom_number + 2
            )
        )

        def is_valid_file(fpath):
            return os.path.exists(fpath) and os.path.getsize(fpath) > 0

        if is_valid_file("crest_best.xyz"):
            target_xyz = "crest_best.xyz"
        elif is_valid_file("xtbopt.xyz"):
            target_xyz = "xtbopt.xyz"
        elif is_valid_file("test.xyz"):
            target_xyz = "test.xyz"
        else:
            raise RuntimeError("Fatal: 3D input coordinates generation failed.")
        print(f"DEBUG: 最終採用的結構檔案是 -> {target_xyz}")
        # Run the calculation:
        command = f"CHARGE={charge}; {XTB_671} {target_xyz} --opt normal -c $CHARGE --iterations 4000 > out_dump 2>&1"
        system(command)

        #Read the output:
        if not os.path.exists("./out_dump"):
            raise RuntimeError("xtb calculation completely failed (out_dump missing).")

        with open("./out_dump", "r") as f:
            text_content = f.readlines()

        output_index = [
            i
            for i in range(len(text_content))
            if "Property Printout" in text_content[i]
        ]
        if not output_index:
            print("===== XTB OUTPUT DUMP START =====")
            print("".join(text_content[-50:]))  # 印出最後 50 行
            print("===== XTB OUTPUT DUMP END ====")
            raise RuntimeError("xtb output format error or calculation failed.")

        text_content = text_content[output_index[0] :]
        homo_data = [x for x in text_content if "(HOMO)" in x]
        lumo_data = [x for x in text_content if "(LUMO)" in x]
        homo_lumo_gap = [x for x in text_content if "HOMO-LUMO GAP" in x]
        mol_dipole = [
            text_content[i : i + 4]
            for i, x in enumerate(text_content)
            if "molecular dipole:" in x
        ]

        # 【彈性與強化的 Token 提取數值，避免空格數量導致的 index 錯位 Bug】
        lumo_tokens = [t for t in lumo_data[0].split() if t != ""]
        homo_tokens = [t for t in homo_data[0].split() if t != ""]
        gap_tokens = [t for t in homo_lumo_gap[0].split() if t != ""]
        dipole_tokens = [t for t in mol_dipole[0][-1].split() if t != ""]

        lumo_idx = [i for i, t in enumerate(lumo_tokens) if "(LUMO)" in t][0]
        homo_idx = [i for i, t in enumerate(homo_tokens) if "(HOMO)" in t][0]

        lumo_val = float(lumo_tokens[lumo_idx - 1])
        homo_val = float(homo_tokens[homo_idx - 1])

        if "eV" in gap_tokens:
            homo_lumo_val = float(gap_tokens[gap_tokens.index("eV") - 1])
        else:
            homo_lumo_val = float(gap_tokens[-2])

        mol_dipole_val = float(dipole_tokens[-1])

        # Determine value of custom function for optimization
        HL_range_rest = (
            homo_lumo_val  # Good range for the HL gap: 0.8856-3.2627
        )
        if 0.8856 <= HL_range_rest <= 3.2627:
            HL_range_rest = 1.0
        elif HL_range_rest < 0.8856:
            HL_range_rest = 0.1144 + homo_lumo_val
        else:
            HL_range_rest = 4.2627 - HL_range_rest
        combined = (
            mol_dipole_val + HL_range_rest - lumo_val
        )  # Maximize this function

        # Compute calibrated homo and lumo levels
        homo_cal = homo_val * 0.8051030400316004 + 2.5376777453204133
        lumo_cal = lumo_val * 0.8787863933542347 + 3.7912767464357200

        # Define parameters for Scharber model
        A = 433.11633173034136
        B = 2.3353220382662894
        Pin = 900.1393292842149

        # Scharber model objective 1
        voc_1 = (abs(homo_cal) - abs(-4.3)) - 0.3
        if voc_1 < 0.0:
            voc_1 = 0.0
        lumo_offset_1 = lumo_cal + 4.3
        if lumo_offset_1 < 0.3:
            pce_1 = 0.0
        else:
            jsc_1 = gaussian(lumo_cal - homo_cal, A, B)
            if jsc_1 > 415.22529811760637:
                jsc_1 = 415.22529811760637
            pce_1 = 100 * voc_1 * 0.65 * jsc_1 / Pin

        # Scharber model objective 2
        voc_2 = (abs(-5.5) - abs(lumo_cal)) - 0.3
        if voc_2 < 0.0:
            voc_2 = 0.0
        lumo_offset_2 = -3.6 - lumo_cal
        if lumo_offset_2 < 0.3:
            pce_2 = 0.0
        else:
            jsc_2 = gaussian(lumo_cal - homo_cal, A, B)
            if jsc_2 > 415.22529811760637:
                jsc_2 = 415.22529811760637
            pce_2 = 100 * voc_2 * 0.65 * jsc_2 / Pin

        pce_pcbm_sas = pce_1 - sas
        pce_pcdtbt_sas = pce_2 - sas
        # print(f"[DEBUG 數值分析]")
        # print(f"HOMO (raw): {homo_val:.4f}, LUMO (raw): {lumo_val:.4f}, GAP: {homo_lumo_val:.4f}")
        # print(f"HOMO (cal): {homo_cal:.4f}, LUMO (cal): {lumo_cal:.4f}")
        # print(f"offset_1: {lumo_offset_1:.4f}, offset_2: {lumo_offset_2:.4f}")
        # print(f"pce_1: {pce_1:.4f}, pce_2: {pce_2:.4f}, SAScore: {sas:.4f}")
        # 回傳 6 個數值供 API 外部呼叫
        return (
            mol_dipole_val,
            homo_lumo_val,
            lumo_val,
            combined,
            pce_pcbm_sas,
            pce_pcdtbt_sas,
        )

    finally:
        os.chdir(owd)
        tmp_dir.cleanup()


def get_fingerprint(smile, nBits, ecfp_degree=2):
    m1 = Chem.MolFromSmiles(smile)
    fp = AllChem.GetMorganFingerprintAsBitVect(m1, ecfp_degree, nBits=nBits)
    x = np.zeros((0,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, x)

    return x


if __name__ == "__main__":
    # calculate fitness values
    smi = "c1ccccc1"
    res = get_properties(smi)
    print(f"PCE Results: {res}")