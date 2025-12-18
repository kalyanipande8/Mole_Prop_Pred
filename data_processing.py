import torch
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.preprocessing import StandardScaler

def smiles_to_graph(smiles, y=None):
    """
    Converts a SMILES string to a PyTorch Geometric Data object.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Node features: Atomic number
    atom_features = []
    for atom in mol.GetAtoms():
        atom_features.append([atom.GetAtomicNum(), atom.GetDegree(), atom.GetImplicitValence()])
    x = torch.tensor(atom_features, dtype=torch.float)

    # Edge features: Bond type
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index.append([start, end])
        edge_index.append([end, start])
        
        bond_type = bond.GetBondTypeAsDouble()
        edge_attr.append([bond_type])
        edge_attr.append([bond_type])

    if not edge_index: # Handle single atom molecules or no bonds
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    if y is not None:
        y = torch.tensor([y], dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, smiles=smiles)
    return data

def generate_ecfp(smiles, radius=2, nBits=2048):
    """
    Generates ECFP fingerprints for a SMILES string.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
    return np.array(fp)

class MoleculeDataset:
    def __init__(self, csv_path, smiles_col='smiles', target_cols=None):
        self.df = pd.read_csv(csv_path)
        self.smiles_col = smiles_col
        self.target_cols = target_cols
        self.graphs = []
        self.fingerprints = []
        self.valid_indices = []
        
        self.process()

    def process(self):
        print(f"Processing {len(self.df)} molecules...")
        for idx, row in self.df.iterrows():
            smiles = row[self.smiles_col]
            y = row[self.target_cols].values if self.target_cols else None
            
            # Graph
            graph = smiles_to_graph(smiles, y)
            
            # Fingerprint
            fp = generate_ecfp(smiles)
            
            if graph is not None and fp is not None:
                self.graphs.append(graph)
                self.fingerprints.append(fp)
                self.valid_indices.append(idx)
        
        self.fingerprints = np.array(self.fingerprints)
        print(f"Successfully processed {len(self.graphs)} molecules.")

    def get_graph_loader(self, batch_size=32, shuffle=True):
        return DataLoader(self.graphs, batch_size=batch_size, shuffle=shuffle)

    def get_fingerprints(self):
        y = self.df.iloc[self.valid_indices][self.target_cols].values if self.target_cols else None
        return self.fingerprints, y
