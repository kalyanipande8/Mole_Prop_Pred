import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
from data_processing import MoleculeDataset
from models import GNNModel, MLPModel
import os

def train_gnn(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate_gnn(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            loss = criterion(out, data.y)
            total_loss += loss.item()
            all_preds.append(out.cpu().numpy())
            all_labels.append(data.y.cpu().numpy())
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    mse = mean_squared_error(all_labels, all_preds)
    r2 = r2_score(all_labels, all_preds)
    return total_loss / len(loader), mse, r2

def train_mlp(model, X_train, y_train, optimizer, criterion, device, batch_size=32):
    model.train()
    X_train = torch.tensor(X_train, dtype=torch.float).to(device)
    y_train = torch.tensor(y_train, dtype=torch.float).to(device)
    
    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    total_loss = 0
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        out = model(X_batch)
        loss = criterion(out, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate_mlp(model, X_test, y_test, criterion, device):
    model.eval()
    X_test = torch.tensor(X_test, dtype=torch.float).to(device)
    y_test = torch.tensor(y_test, dtype=torch.float).to(device)
    
    with torch.no_grad():
        out = model(X_test)
        loss = criterion(out, y_test)
        mse = mean_squared_error(y_test.cpu().numpy(), out.cpu().numpy())
        r2 = r2_score(y_test.cpu().numpy(), out.cpu().numpy())
    return loss.item(), mse, r2

def main():
    # Configuration
    DATA_PATH = '../data/raw/sample_data.csv'
    TARGET_COLS = ['prop1', 'prop2', 'prop3', 'prop4', 'prop5', 'prop6', 'prop7']
    EPOCHS = 50
    HIDDEN_DIM = 64
    LR = 0.01
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using device: {DEVICE}")

    # Load Data
    dataset = MoleculeDataset(DATA_PATH, target_cols=TARGET_COLS)
    
    # Split Data (Indices)
    indices = list(range(len(dataset.graphs)))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
    # --- GNN Training ---
    print("\n--- Training GNN ---")
    train_graphs = [dataset.graphs[i] for i in train_idx]
    test_graphs = [dataset.graphs[i] for i in test_idx]
    
    train_loader = DataLoader(train_graphs, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=4, shuffle=False)
    
    num_node_features = dataset.graphs[0].num_node_features
    num_classes = len(TARGET_COLS)
    
    gnn_model = GNNModel(num_node_features, HIDDEN_DIM, num_classes).to(DEVICE)
    optimizer = optim.Adam(gnn_model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    gnn_losses = []
    for epoch in range(EPOCHS):
        loss = train_gnn(gnn_model, train_loader, optimizer, criterion, DEVICE)
        gnn_losses.append(loss)
        if (epoch+1) % 10 == 0:
            print(f'Epoch {epoch+1}, Loss: {loss:.4f}')
            
    _, gnn_mse, gnn_r2 = evaluate_gnn(gnn_model, test_loader, criterion, DEVICE)
    print(f'GNN Test MSE: {gnn_mse:.4f}, R2: {gnn_r2:.4f}')

    # --- MLP (ECFP) Training ---
    print("\n--- Training MLP (ECFP) ---")
    X, y = dataset.get_fingerprints()
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    mlp_model = MLPModel(X.shape[1], HIDDEN_DIM, num_classes).to(DEVICE)
    optimizer = optim.Adam(mlp_model.parameters(), lr=LR)
    
    mlp_losses = []
    for epoch in range(EPOCHS):
        loss = train_mlp(mlp_model, X_train, y_train, optimizer, criterion, DEVICE)
        mlp_losses.append(loss)
        if (epoch+1) % 10 == 0:
            print(f'Epoch {epoch+1}, Loss: {loss:.4f}')
            
    _, mlp_mse, mlp_r2 = evaluate_mlp(mlp_model, X_test, y_test, criterion, DEVICE)
    print(f'MLP Test MSE: {mlp_mse:.4f}, R2: {mlp_r2:.4f}')
    
    # Comparison Plot
    plt.figure(figsize=(10, 5))
    plt.plot(gnn_losses, label='GNN Loss')
    plt.plot(mlp_losses, label='MLP Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Loss Comparison')
    plt.savefig('../notebooks/training_comparison.png')
    print("\nTraining comparison plot saved to notebooks/training_comparison.png")

if __name__ == "__main__":
    main()
