# # -*- coding: utf-8 -*-
# """
# Created on Fri Jun  9 12:58:37 2023

# @author: aksha
# """

# import os 
# import uuid
# import time
# import subprocess
# import itertools
# import argparse
# import multiprocessing    
# from pathlib import Path

# from .filter_ import process_molecule 


# def _safe_remove(*file_paths):
#     """安全刪除暫存檔，忽略不存在的檔案"""
#     for path in file_paths:
#         if path:
#             try:
#                 Path(path).unlink(missing_ok=True)
#             except Exception:
#                 pass


# def check_energy(lig_): 
#     """
#     Check the quality of a generated structure by computing its total energy using the Open Babel obenergy tool.
#     """
#     if not os.path.exists(lig_):
#         print(f"[Debug Error] check_energy: 檔案不存在 -> {lig_}")
#         return 10000

#     try: 
#         ob_cmd = ['obenergy', lig_]
#         command_obabel_check = subprocess.run(ob_cmd, capture_output=True)
#         stdout_str = command_obabel_check.stdout.decode("utf-8").strip()
        
#         if not stdout_str:
#             print(f"[Debug Error] obenergy 無輸出 (stderr: {command_obabel_check.stderr.decode('utf-8')})")
#             return 10000

#         lines = stdout_str.split('\n')
#         command_obabel_check = lines[-1] if len(lines) > 0 else lines[-2]
#         total_energy = float(command_obabel_check.split(' ')[-2])
#     except Exception as e: 
#         print(f"[Debug Error] check_energy 算能量失敗: {e}")
#         total_energy = 10000 # Calculation has failed. 
        
#     return total_energy


# def _run_generic_docking(receptor_path, lig_location, out_location, center, size, exhaustiveness, method='qvina'):
#     """通用 Docking 執行器，統一處理解析邏輯"""
#     if not os.path.exists(receptor_path):
#         print(f"[Debug Error] 受體檔案不存在: {receptor_path}")
#         return 10000

#     if method == 'qvina': 
#         exe_path = "./tartarus/data/qvina"
#     elif method == 'smina': 
#         exe_path = "./tartarus/data/smina"
#     else: 
#         raise Exception('Possible docking softwares: qvina/smina')

#     if not os.path.exists(exe_path):
#         print(f"[Debug Error] Docking 執行檔不存在: {exe_path}")
#         return 10000

#     cmd = [
#         exe_path, 
#         "--receptor", receptor_path, 
#         "--ligand", lig_location, 
#         "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]), 
#         "--size_x", str(size[0]), "--size_y", str(size[1]), "--size_z", str(size[2]), 
#         "--exhaustiveness", str(exhaustiveness), 
#         "--out", out_location
#     ]
    
#     command_run = subprocess.run(cmd, capture_output=True)

#     # Ensure the pose of the output molecule is not broken: 
#     pose_energy = check_energy(out_location)
#     if pose_energy == 10000: # broken molecule generated (docking failed)
#         print(f"[Debug Error] Pose energy 檢查失敗 (Docking output pose 壞掉或未生成)")
#         return 10000
        
#     # Obtain the docking score: 
#     stdout_lines = command_run.stdout.decode("utf-8").split('\n')

#     docking_score = []
#     for item in stdout_lines: 
#         line_split = [x for x in item.split(' ') if x != '']
#         if len(line_split) == 4: 
#             try: 
#                 _ = float(line_split[0])
#                 vr_2 = float(line_split[1])
#                 _ = float(line_split[2])
#                 _ = float(line_split[3])
#                 docking_score.append(vr_2)
#             except: 
#                 continue

#     if not docking_score:
#         print(f"[Debug Error] 無法從 Docking 輸出解析出分數！")
#         return 10000

#     return min(docking_score)


# def run_docking_1syh(lig_location, out_location, method='qvina'): 
#     exh = 10 if method == 'qvina' else 100
#     return _run_generic_docking(
#         "./tartarus/docking_structures/1syh/prot.pdbqt", 
#         lig_location, out_location, 
#         center=(21.492800140380858, 13.457733376820881, 23.175899950663247), 
#         size=(20, 20, 20), exhaustiveness=exh, method=method
#     )


# def run_docking_4lde(lig_location, out_location, method='qvina'): 
#     exh = 10 if method == 'qvina' else 100
#     return _run_generic_docking(
#         "./tartarus/docking_structures/4lde/prot.pdbqt", 
#         lig_location, out_location, 
#         center=(-2.942962976793448, -12.915592617458767, -50.99233344749168), 
#         size=(20, 20, 20), exhaustiveness=exh, method=method
#     )


# def run_docking_6y2f(lig_location, out_location, method='qvina'): 
#     exh = 10 if method == 'qvina' else 100
#     return _run_generic_docking(
#         "./tartarus/docking_structures/6y2f/prot.pdbqt", 
#         lig_location, out_location, 
#         center=(11.026168696851615, -0.6082891440804464, 20.840999947973046), 
#         size=(10, 10, 10), exhaustiveness=exh, method=method
#     )


# def generate_unique_file_name(base_name, extension):
#     timestamp = int(time.time() * 1000)
#     unique_id = uuid.uuid4().hex
#     file_name = f"{base_name}_{timestamp}_{unique_id}.{extension}"
#     return file_name


# def perform_calc_single(smi, receptor_type, docking_program='qvina'): 
#     output_filename = None
#     out_location = None

#     try: 
#         pass_filt = process_molecule(smi)
#         if pass_filt[1] == 'Fail': 
#             print(f"[Debug] 分子未通過 process_molecule 篩選！")
#             return 10**4
    
#         output_filename = generate_unique_file_name('lig', 'pdbqt')

#         obabel_path = "/home/ryanlin/anaconda3/envs/tartarus/bin/obabel"
#         cmd = [obabel_path, "-ismi", "-:" + smi, "-O", output_filename, "--gen3d", "--partialcharge", "gasteiger"]
        
#         res = subprocess.run(cmd, timeout=20, capture_output=True)
        
#         # Ensure a stable molecule: 
#         lig_energy = check_energy(output_filename)
#         print(f"[Debug] 生成 Ligand {output_filename} 能量: {lig_energy}")

#         if lig_energy >= 10000:
#             print(f"[Debug Error] Ligand 能量過高或檔案生成失敗！")
#             _safe_remove(output_filename)
#             return 10**4

#         # Specifying docking input file & output file: 
#         lig_location = output_filename
#         out_location = generate_unique_file_name('pose', 'pdbqt')
        
#         # Perform docking: 
#         score_ = 10**4
#         if receptor_type == '1syh': 
#             score_ = run_docking_1syh(lig_location, out_location, method=docking_program)
#         elif receptor_type == '4lde': 
#             score_ = run_docking_4lde(lig_location, out_location, method=docking_program)
#         elif receptor_type == '6y2f': 
#             score_ = run_docking_6y2f(lig_location, out_location, method=docking_program)
#         else:
#             print(f"[Debug Error] 未知的 receptor_type: {receptor_type}")

#         _safe_remove(output_filename, out_location)
#         return score_

#     except Exception as e: 
#         print(f"[Debug Crash Exception]: {e}")
#         _safe_remove(output_filename, out_location)
#         return 10**4


# if __name__ == '__main__': 
#     smi = 'C1=NC2=C(N=C1)C(=CC=N2)C1=CC=NC2=C1N=CN=C2'
    
#     for receptor in ['1syh', '4lde', '6y2f']:
#         print(f"\n--- Testing Receptor: {receptor} ---")
#         score = perform_calc_single(smi, receptor, docking_program='qvina')
#         print(f"Final Docking Score for {receptor}: {score}")


# -*- coding: utf-8 -*-
"""
Created on Fri Jun  9 12:58:37 2023

@author: aksha
"""

import os 
import uuid
import time
import subprocess
import itertools
import argparse
import multiprocessing    

from .filter_ import process_molecule 


def check_energy(lig_): 
    """
    Check the quality of a generated structure by computing its total energy using the Open Babel obenergy tool.
    Parameters:
        lig_ (str): the name of the ligand file in PDBQT format.
    Returns:
        total_energy (float): the computed total energy of the ligand in Kcal/mol.
    """
    # Check the quality of generated structure (some post-processing quality control):
    try: 
        ob_cmd = ['obenergy', lig_]
        command_obabel_check = subprocess.run(ob_cmd, capture_output=True)
        command_obabel_check = command_obabel_check.stdout.decode("utf-8").split('\n')[-2]
        total_energy         = float(command_obabel_check.split(' ')[-2])
    except: 
        total_energy = 10000 # Calculation has failed. 
        
    return total_energy


    

def run_docking_1syh(lig_location, out_location, method='qvina'): 
    """
    Perform molecular docking with a specific methods (QuickVina/Smina) on the 1SYH protein. 
    An exhaustiveness of 10 is used for the QuickVina calculations, while an 
    exhaustivesness of 100 is used for a smina calculation 

    Parameters
    ----------
    method : str, The calculation type to be run qvina/smina 

    Returns
    -------
    (float) Docking score.
    """
    if method == 'qvina': 
        command_run = subprocess.run(["./tartarus/data/qvina", "--receptor", "./tartarus/docking_structures/1syh/prot.pdbqt", "--ligand", lig_location, "--center_x", "21.492800140380858", "--center_y", "13.457733376820881", "--center_z", "23.175899950663247", "--size_x", "20", "--size_y", "20", "--size_z", "20", "--exhaustiveness", "20", "--out", out_location], capture_output=True)#10
    elif method == 'smina': 
        command_run = subprocess.run(["./tartarus/data/smina", "--receptor", "./tartarus/docking_structures/1syh/prot.pdbqt", "--ligand", lig_location, "--center_x", "21.492800140380858", "--center_y", "13.457733376820881", "--center_z", "23.175899950663247", "--size_x", "20", "--size_y", "20", "--size_z", "20", "--exhaustiveness", "100", "--out", out_location], capture_output=True)
    else: 
        raise Exception('Possible docking softwares: qvina/smina')

    # Ensure the pose of the output molecule is not broken: 
    pose_energy = check_energy(out_location)
    if pose_energy == 10000: # broken molecule generated (docking failed)
        return 10000
        
    # Obtain the docking score: 
    command_run = command_run.stdout.decode("utf-8").split('\n')

    docking_score = []
    for item in command_run: 
        line_split = item.split(' ')
        line_split = [x for x in line_split if x != '']
        if len(line_split) == 4: 
            try: 
                _ = float(line_split[0])
                vr_2 = float(line_split[1])
                _ = float(line_split[2])
                _ = float(line_split[3])
                docking_score.append(vr_2)
            except: 
                continue
    docking_score = min(docking_score)

    return docking_score


def run_docking_4lde(lig_location, out_location, method='qvina'): 
    """
    Perform molecular docking with a specific methods (QuickVina/Smina) on the 4LDE protein. 
    An exhaustiveness of 10 is used for the QuickVina calculations, while an 
    exhaustivesness of 100 is used for a smina calculation 

    Parameters
    ----------
    method : str, The calculation type to be run qvina/smina 

    Returns
    -------
    (float) Docking score.
    """
    if method == 'qvina': 
        command_run = subprocess.run(["./tartarus/data/qvina", "--receptor", "./tartarus/docking_structures/4lde/prot.pdbqt", "--ligand", lig_location, "--center_x", "-2.942962976793448", "--center_y", "-12.915592617458767", "--center_z", "-50.99233344749168", "--size_x", "20", "--size_y", "20", "--size_z", "20", "--exhaustiveness", "20", "--out", out_location], capture_output=True)#10
    elif method == 'smina': 
        command_run = subprocess.run(["./tartarus/data/smina", "--receptor", "./tartarus/docking_structures/4lde/prot.pdbqt", "--ligand", lig_location, "--center_x", "-2.942962976793448", "--center_y", "-12.915592617458767", "--center_z", "-50.99233344749168", "--size_x", "20", "--size_y", "20", "--size_z", "20", "--exhaustiveness", "100", "--out", out_location], capture_output=True)
    else: 
        raise Exception('Possible docking softwares: qvina/smina')

    # Ensure the pose of the output molecule is not broken: 
    pose_energy = check_energy(out_location)
    if pose_energy == 10000: # broken molecule generated (docking failed)
        return 10000
        
    # Obtain the docking score: 
    command_run = command_run.stdout.decode("utf-8").split('\n')

    docking_score = []
    for item in command_run: 
        line_split = item.split(' ')
        line_split = [x for x in line_split if x != '']
        if len(line_split) == 4: 
            try: 
                _ = float(line_split[0])
                vr_2 = float(line_split[1])
                _ = float(line_split[2])
                _ = float(line_split[3])
                docking_score.append(vr_2)
            except: 
                continue
    docking_score = min(docking_score)

    return docking_score


def run_docking_6y2f(lig_location, out_location, method='qvina'): 
    """
    Perform molecular docking with a specific methods (QuickVina/Smina) on the 6Y2F protein. 
    An exhaustiveness of 10 is used for the QuickVina calculations, while an 
    exhaustivesness of 100 is used for a smina calculation 

    Parameters
    ----------
    method : str, The calculation type to be run qvina/smina 

    Returns
    -------
    (float) Docking score.
    """
    if method == 'qvina': 
        command_run = subprocess.run(["./tartarus/data/qvina", "--receptor", "./tartarus/docking_structures/6y2f/prot.pdbqt", "--ligand", lig_location, "--center_x", "11.026168696851615", "--center_y", "-0.6082891440804464", "--center_z", "20.840999947973046", "--size_x", "10", "--size_y", "10", "--size_z", "10", "--exhaustiveness", "20", "--out", out_location], capture_output=True)#10
    elif method == 'smina': 
        command_run = subprocess.run(["./tartarus/data/smina", "--receptor", "./tartarus/docking_structures/6y2f/prot.pdbqt", "--ligand", lig_location, "--center_x", "11.026168696851615", "--center_y", "-0.6082891440804464", "--center_z", "20.840999947973046", "--size_x", "10", "--size_y", "10", "--size_z", "10", "--exhaustiveness", "100", "--out", out_location], capture_output=True)
    else: 
        raise Exception('Possible docking softwares: qvina/smina')

    # Ensure the pose of the output molecule is not broken: 
    pose_energy = check_energy(out_location)
    if pose_energy == 10000: # broken molecule generated (docking failed)
        return 10000
        
    # Obtain the docking score: 
    command_run = command_run.stdout.decode("utf-8").split('\n')

    docking_score = []
    for item in command_run: 
        line_split = item.split(' ')
        line_split = [x for x in line_split if x != '']
        if len(line_split) == 4: 
            try: 
                _ = float(line_split[0])
                vr_2 = float(line_split[1])
                _ = float(line_split[2])
                _ = float(line_split[3])
                docking_score.append(vr_2)
            except: 
                continue
    docking_score = min(docking_score)

    return docking_score


def generate_unique_file_name(base_name, extension):
    timestamp = int(time.time() * 1000)
    unique_id = uuid.uuid4().hex
    file_name = f"{base_name}_{timestamp}_{unique_id}.{extension}"
    return file_name


def perform_calc_single(smi, receptor_type, docking_program='qvina'): 
    """
    Performs docking calculations on a single molecule-receptor pair.
    
    This function takes a molecule (in SMILES format), a receptor type, and an optional docking program 
    (default: 'qvina' / 'smina'). It generates a 3D structure for the molecule, performs energy check, and 
    runs a docking simulation with the receptor specified. It returns the docking score.
    
    Parameters
    ----------
    smi : str
        The SMILES string of the molecule.
    
    receptor_type : str
        The type of the receptor. This function currently supports '1syh', '4lde', and '6y2f'.
    
    docking_program : str, optional
        The docking software to be used for the docking calculation. Default is 'qvina'.
    
    Returns
    -------
    float
        The docking score of the molecule with the receptor. If the process fails or the 
        molecule's energy is too high, the function returns a value of 10^4.
    
    Raises
    ------
    It does not raise any exceptions, but rather catches them and returns a docking score of 10^4.
    
    Notes
    -----
    The function employs Open Babel ('obabel') for the 3D structure generation of the molecule 
    and the specified docking program for the docking process. Intermediate files (pdbqt format) 
    created during the execution are deleted before the function returns.
    """
    try: 
    
        pass_filt =  process_molecule(smi)
        if pass_filt[1] == 'Fail': 
            return 10**4
    
        output_filename = generate_unique_file_name('lig', 'pdbqt')
        # print('smi: {} fname: {}'.format(smi, output_filename))
        cmd = ["obabel", "-ismi","-:" + smi,"-O", output_filename, "--gen3d"]
        subprocess.run(cmd, timeout=20)
        
        # Ensure a stable molecule: 
        lig_energy = check_energy(output_filename)
    
        # Specifying docking input file & output file: 
        lig_location = output_filename
        out_location = generate_unique_file_name('pose', 'pdbqt')
        
        # Perform docking: 
        if lig_energy < 10000: 
            if receptor_type == '1syh': 
                score_ = run_docking_1syh(lig_location, out_location, method=docking_program)
            if receptor_type == '4lde': 
                score_ = run_docking_4lde(lig_location, out_location, method=docking_program)
            if receptor_type == '6y2f': 
                score_ = run_docking_6y2f(lig_location, out_location, method=docking_program)
        else: 
            return 10**4
    
                
        os.system('rm {} {}'.format(output_filename, out_location))
        
    except: 
        os.system('rm {} {}'.format(output_filename, out_location))
        return 10**4

    return score_


if __name__ == '__main__': 
    
    smi = 'C1=NC2=C(N=C1)C(=CC=N2)C1=CC=NC2=C1N=CN=C2'
    
    # Run calculation for the 1syh recepotor: 
    score = perform_calc_single(smi, '1syh', docking_program='qvina')

    # Run calculation for the 4lde recepotor: 
    score = perform_calc_single(smi, '4lde', docking_program='qvina')

    # Run calculation for the 6y2f recepotor: 
    score = perform_calc_single(smi, '6y2f', docking_program='qvina')




