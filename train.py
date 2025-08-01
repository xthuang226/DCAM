import torch
from torch.utils.data import DataLoader
from models import GlobalBranch, LocalBranch, FusionModule, Classifier
from datasets.deepsea_dataset import DeepSEADataset
from config import Config
import pickle

# 加载Dna2Vec词汇表
with open('data/dna2vec/dna2vec_6mer_vocab.pkl', 'rb') as f:
    vocab = pickle.load(f)

train_ds = DeepSEADataset('data/X_train.bin', 'data/y_train.bin', vocab)
train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=4)

model = torch.nn.Sequential(
    GlobalBranch(),
    LocalBranch(vocab_size=len(vocab)),
    FusionModule(global_dim=256, local_dim=480),
    Classifier()
).to('cuda')

criterion = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=Config.LR)

for epoch in range(Config.EPOCHS):
    for xg, xl, y in train_loader:
        xg, xl, y = xg.to('cuda'), xl.to('cuda'), y.to('cuda')
        optimizer.zero_grad()
        out = model(xg, xl)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")