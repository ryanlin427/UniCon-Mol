import os
import pathlib as pl
from pathlib import Path
import subprocess as sp
import tempfile
import time
import warnings

import numpy as np
from openbabel import pybel as pb
from pyscf import dft, gto, lib, scf, tddft
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from .utils import run_command, suppress_output

rdBase.DisableLog('rdApp.error')
warnings.filterwarnings(
    'ignore', message="Using default_file_mode other than 'r' is deprecated."
)

electronvolt = 27.211386245988

# Setup xTB and CREST executable paths safely from XTBHOME environment variable
# 強制指定健康的官方 xtb 路徑，並置於 PATH 最前端以供 crest 調用
os.environ['XTBHOME'] = '/home/ryanlin/xtb-6.3.3'
# 1. 確保將健康的官方 xtb 放進 PATH 最前方，讓 crest 內部能正確調用
os.environ['PATH'] = f"/home/ryanlin/xtb-6.3.3/bin:{os.environ.get('PATH', '')}"

# 2. 明確指定 xtb 為官方健康獨立版，crest 則沿用系統/conda 內的執行檔
xtb = pl.Path('/home/ryanlin/xtb-6.3.3/bin/xtb')
crest = pl.Path('crest')  # 會自動抓取 ~/anaconda3/envs/tartarus0000/bin/crest


class molecule:

  def __init__(self, smiles, name, file=''):
    self.name = name
    self.smiles = smiles
    self.file = file
    self.generate_coordinates()
    return

  def generate_coordinates_rdkit(self):
    try:
      self.mol = Chem.MolFromSmiles(self.smiles)
      if self.mol is None:
        raise ValueError("RDKit 轉換分子圖失敗")
      
      self.mol = Chem.AddHs(self.mol)
      
      # EmbedMolecule 失敗時通常回傳 -1，需主動檢查
      embed_status = AllChem.EmbedMolecule(self.mol)
      if embed_status == -1:
        raise ValueError("RDKit 3D 構型嵌入失敗")
        
      AllChem.MMFFOptimizeMolecule(self.mol)
      Chem.rdMolTransforms.CanonicalizeMol(
          self.mol, normalizeCovar=True, ignoreHs=False
      )
      
      block = Chem.MolToMolBlock(self.mol)
      blocklines = block.split('\n')
      self.xyz = []
      self.atoms = []
      for line in blocklines[4:]:
        if len(line.split()) == 4:
          break
        self.atoms.append(line.split()[3])
        self.xyz.append([
            float(line.split()[0]),
            float(line.split()[1]),
            float(line.split()[2]),
        ])
      self.xyz = np.array(self.xyz)
      self.atom_count = len(self.atoms)
    except Exception as e:
      raise ValueError(f"RDKit 生成 3D 座標失敗: {e}")

  def generate_coordinates_obabel(self):
      try:
        self.mol = pb.readstring('smi', self.smiles)
        self.mol.make3D()
        block = self.mol.write('xyz')
        blocklines = block.split('\n')
        self.xyz = []
        self.atoms = []
        for line in blocklines[2:-1]:
          self.atoms.append(line.split()[0])
          self.xyz.append([
              float(line.split()[1]),
              float(line.split()[2]),
              float(line.split()[3]),
          ])
        self.xyz = np.array(self.xyz)
        self.atom_count = len(self.atoms)
      except Exception as e:
        raise ValueError(f"OpenBabel 生成 3D 座標失敗: {e}")

  def generate_coordinates_from_file(self):
    cwd = pl.Path.cwd()
    try:
      with open(pl.Path(cwd / self.file), 'r') as f:
        block = f.read()
        blocklines = block.split('\n')
        self.xyz = []
        self.atoms = []
        for line in blocklines[2:-1]:
          self.atoms.append(line.split()[0])
          self.xyz.append([
              float(line.split()[1]),
              float(line.split()[2]),
              float(line.split()[3]),
          ])
        self.xyz = np.array(self.xyz)
        self.atom_count = len(self.atoms)
    except Exception:
      raise ValueError(
          'ERROR: could not generate xyz coordinates for molecule'
          f' {self.smiles} from file. Exiting.'
      )
      #exit()
    return

  def generate_coordinates(self):
    if len(self.file) != 0:
      self.generate_coordinates_from_file()
    else:
      energies = []
      try:
        self.generate_coordinates_obabel()
        self.write_xyz()
        energies.append(self.xtb_energy(self.file))
        sp.run(
            ['mv', self.file, 'obabel.xyz'],
            stdout=sp.DEVNULL,
            stderr=sp.DEVNULL,
        )
      except Exception:
        energies.append(10000.0)

      try:
        self.generate_coordinates_rdkit()
        self.write_xyz()
        energies.append(self.xtb_energy(self.file))
        sp.run(
            ['mv', self.file, 'rdkit.xyz'],
            stdout=sp.DEVNULL,
            stderr=sp.DEVNULL,
        )
      except Exception:
        energies.append(10000.0)

      if energies[0] == 10000.0 and energies[1] == 10000.0:
        raise ValueError(
            'ERROR: could not generate xyz coordinates for molecule'
            f' {self.smiles} from both OpenBabel and RDKit.'
        )
      elif np.argmin(energies) == 0:
        sp.run(
            ['mv', 'obabel.xyz', self.file],
            stdout=sp.DEVNULL,
            stderr=sp.DEVNULL,
        )
        sp.run(['rm', 'rdkit.xyz'], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
      elif np.argmin(energies) == 1:
        sp.run(
            ['mv', 'rdkit.xyz', self.file],
            stdout=sp.DEVNULL,
            stderr=sp.DEVNULL,
        )
        sp.run(['rm', 'obabel.xyz'], stdout=sp.DEVNULL, stderr=sp.DEVNULL)

      self.generate_coordinates_from_file()
      sp.run(
          ['rm', 'gfnff_charges', 'gfnff_topo'],
          stdout=sp.DEVNULL,
          stderr=sp.DEVNULL,
      )
    return

  def xtb_energy(self, file):
    sp.run(
        ['rm', 'gfnff_charges', 'gfnff_topo'],
        stdout=sp.DEVNULL,
        stderr=sp.DEVNULL,
    )
    output = sp.run(
        [str(xtb), file, '--gfnff'], stdout=sp.PIPE, stderr=sp.DEVNULL
    )
    line = [
        li
        for li in output.stdout.decode('utf-8').splitlines()
        if 'TOTAL ENERGY' in li
    ]
    line = line[0].split()
    energy = float(line[3])
    return energy

  def write_xyz(self):
    cwd = pl.Path.cwd()
    text = str(self.atom_count) + '\nGenerated by tadf.py\n'
    for line in range(self.atom_count):
      text += self.atoms[line]
      text += format(format(self.xyz[line][0], '.9f'), '>14s')
      text += format(format(self.xyz[line][1], '.9f'), '>14s')
      text += format(format(self.xyz[line][2], '.9f'), '>14s')
      text += '\n'
    self.file = self.name + '.xyz'
    with open(pl.Path(cwd / self.file), 'w') as f:
      f.write(text)
    return


class computation:

  def __init__(self, file, name, atom_count, verbose=False):
    self.verbose = verbose
    self.file = file
    self.name = name
    self.atom_count = atom_count

    self.clean_files(thorough=False)
    self.pre_xtb()
    self.clean_files(thorough=False)
    self.crest()
    self.clean_files(thorough=False)
    self.xtb()
    self.clean_files(thorough=True)
    self.pyscf()

    os.system(f'rm -rf MRMSD {self.file} gfnff_adjacency tmp*')
    return

  def pre_xtb(self):
    sp.run(
        [
            str(xtb),
            self.file,
            '--gfn',
            '0',
            '--opt',
            'normal',
            '--iterations',
            '4000',
        ],
        stdout=sp.DEVNULL,
        stderr=sp.DEVNULL,
    )
    return

  def crest(self):
    sp.run(
        [str(crest), 'xtbopt.xyz', '-gff', '-mquick', '--noreftopo'],
        stdout=sp.DEVNULL,
        stderr=sp.DEVNULL,
    )
    return

  def xtb(self):
    # Safely check if crest_conformers.xyz exists and is non-empty
    if (
        os.path.exists('crest_conformers.xyz')
        and os.path.getsize('crest_conformers.xyz') > 0
    ):
      with open('crest_best.xyz', 'w') as file:
        sp.run(
            ['head', '-n', str(self.atom_count + 2), 'crest_conformers.xyz'],
            stdout=file,
            stderr=sp.DEVNULL,
        )
      target_xyz = 'crest_best.xyz'
    else:
      target_xyz = 'xtbopt.xyz'

    sp.run(
        [
            str(xtb),
            target_xyz,
            '--gfn',
            '0',
            '--opt',
            'normal',
            '--iterations',
            '4000',
        ],
        stdout=sp.DEVNULL,
        stderr=sp.DEVNULL,
    )
    sp.run(
        ['mv', 'xtbopt.xyz', self.file], stdout=sp.DEVNULL, stderr=sp.DEVNULL
    )
    return

  def clean_files(self, thorough=True):
    if thorough:
      sp.run(
          [
              'rm',
              'bondlengths',
              'charges',
              'coord',
              'coord.original',
              'cregen_0.tmp',
              'cregen_1.tmp',
              'cre_members',
              'crest_best.xyz',
              'crest_conformers.xyz',
              'crest.energies',
              'crest_rotamers.xyz',
              'gfnff_charges',
              'gfnff_topo',
              '.history.xyz',
              'struc.xyz',
              'wbo',
              'xtbopt.log',
              '.xtboptok',
              'xtbrestart',
              'xtbtopo.mol',
              'xtblast.xyz',
          ],
          stdout=sp.DEVNULL,
          stderr=sp.DEVNULL,
      )
    else:
      sp.run(
          ['rm', 'gfnff_charges', 'gfnff_topo'],
          stdout=sp.DEVNULL,
          stderr=sp.DEVNULL,
      )
    return

  def pyscf(self):
    with suppress_output(self.verbose):
      # Restrict internal threads for PySCF matrix algebra

      alloc_threads = int(os.environ.get("OMP_NUM_THREADS", 8))
      lib.num_threads(alloc_threads)

      self.mole = gto.Mole()
      self.mole.atom = self.file
      self.mole.max_memory = 4000  # Cap PySCF memory usage to 4GB

      basis_dict = {
          'H': '6-31G*',
          'He': '6-31G*',
          'Li': '6-31G*',
          'Be': '6-31G*',
          'B': '6-31G*',
          'C': '6-31G*',
          'N': '6-31G*',
          'O': '6-31G*',
          'F': '6-31G*',
          'Ne': '6-31G*',
          'Na': '6-31G*',
          'Mg': '6-31G*',
          'Al': '6-31G*',
          'Si': '6-31G*',
          'P': '6-31G*',
          'S': '6-31G*',
          'Cl': '6-31G*',
          'Ar': '6-31G*',
          'K': '6-31G*',
          'Ca': '6-31G*',
          'Sc': '6-31G*',
          'Ti': '6-31G*',
          'V': '6-31G*',
          'Cr': '6-31G*',
          'Mn': '6-31G*',
          'Fe': '6-31G*',
          'Co': '6-31G*',
          'Ni': '6-31G*',
          'Cu': '6-31G*',
          'Zn': '6-31G*',
          'Ga': '6-31G*',
          'Ge': '6-31G*',
          'As': '6-31G*',
          'Se': '6-31G*',
          'Br': '6-31G*',
          'Kr': '6-31G*',
          'I': 'lanl2dz',
      }
      self.mole.basis = basis_dict
      self.mole.ecp = 'lanl2dz'
      self.mole.build()

      # Singlet calculation
      self.method = dft.RKS(self.mole).density_fit(
          auxbasis='def2-universal-jkfit'
      )
      self.method.xc = 'B3LYP'
      self.method.max_cycle = 512
      self.method.grids.level = 0
      self.method.conv_tol = 1E-7
      self.method.kernel()

      self.calculation = tddft.TDA(self.method)
      self.calculation.nstates = 2
      self.calculation.kernel()
      self.excitation_energies_singlets = self.calculation.e * electronvolt
      self.oscillator_strength_singlets = (
          self.calculation.oscillator_strength(gauge='length')
      )

      # Triplet calculation
      self.calculation.singlet = False
      self.calculation.kernel()
      self.excitation_energies_triplets = self.calculation.e * electronvolt

      # Results
      self.fluorescence_energy = min(self.excitation_energies_singlets)
      self.singlet_triplet_gap = min(self.excitation_energies_singlets) - min(
          self.excitation_energies_triplets
      )
      self.oscillator_strength = self.oscillator_strength_singlets[0]
      self.results = np.array([
          self.fluorescence_energy,
          self.singlet_triplet_gap,
          self.oscillator_strength,
      ])
    return


def get_properties(smi: str, verbose: bool = False, scratch='/tmp'):
  owd = Path.cwd()
  scratch_path = Path(scratch)
  tmp_dir = tempfile.TemporaryDirectory(dir=scratch_path)
  os.chdir(tmp_dir.name)

  system = lambda x: run_command(x, verbose)
  start_time = time.time()

  try:
    mol = molecule(smi, 'random_name')
    mol.write_xyz()

    comp = computation(mol.file, mol.name, mol.atom_count, verbose=verbose)
    results_ = comp.results

    system('rm -rf core.*')
    run_time = time.time() - start_time

    if results_[1] <= 0.0 or results_[0] <= 0.0 or results_[2] <= 0.0:
      st, osc, combined = 10**4, -10**4, -10**4
    else:
      st, osc, combined = (
          results_[1],
          results_[2],
          results_[2] - results_[1] - np.abs(results_[0] - 3.2),
      )

  except Exception as e:
    if verbose:
      import traceback

      print(f'Calculation failed with error: {e}')
      traceback.print_exc()
    st, osc, combined = 10**4, -10**4, -10**4

  os.chdir(owd)
  tmp_dir.cleanup()

  return st, osc, combined


if __name__ == '__main__':
  smi = 'c1ccccc1'
  st, osc, combined = get_properties(smi, verbose=True)
  print(f'Singlet-triplet: {st}')
  print(f'Oscillator strength: {osc}')
  print(f'Combined obj: {combined}')