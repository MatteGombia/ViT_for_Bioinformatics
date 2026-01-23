#Multi Head Self Attention
import torch.nn.functional as F
from torch import nn
import torch
import math

#device = 'cpu'
device = 'cuda'

class MSA(nn.Module):
  def __init__(self, input_dim, embed_dim, num_heads):
    '''
    input_dim: Dimension of input token embeddings
    embed_dim: Dimension of internal key, query, and value embeddings
    num_heads: Number of self-attention heads
    '''

    super().__init__()

    self.input_dim = input_dim
    self.embed_dim = embed_dim
    self.num_heads = num_heads

    self.K_embed = nn.Linear(input_dim, embed_dim, bias=False)
    self.Q_embed = nn.Linear(input_dim, embed_dim, bias=False)
    self.V_embed = nn.Linear(input_dim, embed_dim, bias=False)
    self.out_embed = nn.Linear(embed_dim, embed_dim, bias=False)

  def forward(self, x):
    '''
    x: input of shape (batch_size, max_length, input_dim)
    return: output of shape (batch_size, max_length, embed_dim)
    '''

    batch_size, max_length, given_input_dim = x.shape
    assert given_input_dim == self.input_dim
    assert self.embed_dim % self.num_heads == 0

    # You shouldn't need to initialize any new modules. Everything you need is
    # already in __init__

    # this implementation projects KQV before splitting into multiple heads
    # but you can also split into multiple heads first

    # compute K, Q, V
    K = self.K_embed(x) # (batch_size, max_length, embed_dim)
    Q = self.Q_embed(x) # (batch_size, max_length, embed_dim)
    V = self.V_embed(x) # (batch_size, max_length, embed_dim)

    # split each KQV into heads, by reshaping each into (batch_size, max_length, self.num_heads, indiv_dim)
    indiv_dim = self.embed_dim // self.num_heads
    K = K.reshape(batch_size, max_length, self.num_heads, indiv_dim) # (batch_size, max_length, num_heads, embed_dim / num_heads)
    Q = Q.reshape(batch_size, max_length, self.num_heads, indiv_dim) # (batch_size, max_length, num_heads, embed_dim / num_heads)
    V = V.reshape(batch_size, max_length, self.num_heads, indiv_dim) # (batch_size, max_length, num_heads, embed_dim / num_heads)

    K = K.permute(0, 2, 1, 3) # (batch_size, num_heads, max_length, embed_dim / num_heads)
    Q = Q.permute(0, 2, 1, 3)
    V = V.permute(0, 2, 1, 3)

    K = K.reshape(batch_size * self.num_heads, max_length, indiv_dim)
    Q = Q.reshape(batch_size * self.num_heads, max_length, indiv_dim)
    V = V.reshape(batch_size * self.num_heads, max_length, indiv_dim)

    # transpose and batch matrix multiply
    K_T = K.permute(0, 2, 1) # This is our K transposed so we can do a simple batched matrix multiplication (see torch.bmm for more details and the quick solution)
    # Compute the weights before dividing by square root of d (batch_size * num_heads, max_length, max_length)
    QK = torch.bmm(Q, K_T)  # (batch_size * num_heads, max_length, max_length)

    # calculate weights by dividing everything by the square root of d (self.embed_dim)
    weights = QK / math.sqrt(self.embed_dim)
    # Take the softmax over the last dimension (see torch.functional.Softmax) (batch_size * num_heads, max_length, max_length)
    weights = F.softmax(weights, dim=-1)

    # weights is (batch_size * num_heads, max_length, max_length) and V is (batch_size * self.num_heads, max_length, indiv_dim), so we want the matrix product of weights @ V
    w_V = torch.bmm(weights, V)
    
    # rejoin heads
    w_V = w_V.reshape(batch_size, self.num_heads, max_length, indiv_dim)
    w_V = w_V.permute(0, 2, 1, 3) # (batch_size, max_length, num_heads, embed_dim / num_heads)
    w_V = w_V.reshape(batch_size, max_length, self.embed_dim)

    out = self.out_embed(w_V)

    return out, weights
  
#Layer
class ViTLayer(nn.Module):
  def __init__(self, num_heads, input_dim, embed_dim, mlp_hidden_dim, dropout=0.1):
    '''
    num_heads: Number of heads for multi-head self-attention
    embed_dim: Dimension of internal key, query, and value embeddings
    mlp_hidden_dim: Hidden dimension of the linear layer
    dropout: Dropout rate
    '''

    super().__init__()

    self.input_dim = input_dim
    self.msa = MSA(input_dim, embed_dim, num_heads)

    self.layernorm1 = nn.LayerNorm(embed_dim)
    self.w_o_dropout = nn.Dropout(dropout)
    self.layernorm2 = nn.LayerNorm(embed_dim)
    self.mlp = nn.Sequential(nn.Linear(embed_dim, mlp_hidden_dim),
                              nn.GELU(),
                              nn.Dropout(dropout),
                              nn.Linear(mlp_hidden_dim, embed_dim),
                              nn.Dropout(dropout))

  def forward(self, x):
    '''
    x: input embeddings (batch_size, max_length, input_dim)
    return: output embeddings (batch_size, max_length, embed_dim)
    '''

    # A forward function consists of:
    # 1) LayerNorm of x
    w = self.layernorm1(x)
    # 2) Self-Attention on output of 1)
    w, weights = self.msa(w)
    # 3) Dropout
    w = self.w_o_dropout(w)
    # 4) Residual w/ original x
    w = w + x
    # 5) LayerNorm
    out = self.layernorm2(w)
    # 6) MLP
    out = self.mlp(out)
    # 7) Residual
    out = out + w

    return out, weights
  
#VIT
class ViT(nn.Module):
  def __init__(self, patch_dim, image_dim, num_layers, num_heads, embed_dim, mlp_hidden_dim, num_classes, dropout):
    '''
    patch_dim: patch length and width to split image by
    image_dim: image length and width
    num_layers: number of layers in network
    num_heads: number of heads for multi-head attention
    embed_dim: dimension to project images patches to and dimension to use for position embeddings
    mlp_hidden_dim: hidden dimension of linear layer
    num_classes: number of classes to classify in data
    dropout: dropout rate
    '''

    super().__init__()
    self.num_layers = num_layers
    self.patch_dim = patch_dim
    self.image_dim = image_dim
    self.input_dim = self.patch_dim * self.patch_dim * 3
    self.num_heads = num_heads

    self.patch_embedding = nn.Linear(self.input_dim, embed_dim)
    position_embedding = nn.Parameter(torch.zeros(1, (image_dim // patch_dim) ** 2 + 1, embed_dim))
    self.register_parameter("position_embedding", position_embedding)
    self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
    self.embedding_dropout = nn.Dropout(dropout)

    self.encoder_layers = nn.ModuleList([])
    for i in range(num_layers):
      self.encoder_layers.append(ViTLayer(num_heads, embed_dim, embed_dim, mlp_hidden_dim, dropout))

    self.mlp_head = nn.Linear(embed_dim, num_classes)
    self.layernorm = nn.LayerNorm(embed_dim)

  def forward(self, images):
    '''
    images: raw image data (batch_size, channels, rows, cols)
    '''

    # Don't hardcode dimensions (except for maybe channels = 3), use the variables in __init__.
    # You shouldn't need to add anything else to __init__, all of the embeddings,
    # dropout etc. are already initialized for you.

    # Put the preprocessed patches in variable "out" with shape (batch_size, length, embed_dim).

    # HINT: You can make image patches with .reshape
    # e.g.
    # x = torch.ones((100, 100))
    # x_patches = x.reshape(4, 25, 4, 25)
    # where you have 4 * 4 patches with each patch being 25 by 25

    h = w = self.image_dim // self.patch_dim
    N = images.size(0)
    images = images.reshape(N, 3, h, self.patch_dim, w, self.patch_dim)
    images = torch.einsum("nchpwq -> nhwpqc", images)
    patches = images.reshape(N, h * w, self.input_dim) # (batch, num_patches_per_image, patch_size_unrolled)

    patch_embeddings = self.patch_embedding(patches) # (batch, num_patches_per_image, embed_dim)
    patch_embeddings = torch.cat([torch.tile(self.cls_token, (N, 1, 1)),
                                  patch_embeddings], dim=1)
    out = patch_embeddings + torch.tile(self.position_embedding, (N, 1, 1)) # We add positional embeddings to our tokens (not concatenated)
    # TODO: Pass through our embedding dropout layer
    out = self.embedding_dropout(out)
    # TODO: Pass through each one of our encoder layers
    weights_tot = torch.zeros(N * self.num_heads, out.shape[1], out.shape[1], device=out.device)
    for layer in self.encoder_layers:
        out, weights = layer(out)
        weights_tot = weights_tot + weights

    
    # Pop off and read our classification token we added, see what the value is
    cls_head = self.layernorm(torch.squeeze(out[:, 0], dim=1))
    logits = self.mlp_head(cls_head)
    return logits, weights_tot

def get_vit_tiny(num_classes=2, patch_dim=16, image_dim=96):
    return ViT(patch_dim=patch_dim, image_dim=image_dim, num_layers=12, num_heads=3,
              embed_dim=192, mlp_hidden_dim=768, num_classes=num_classes, dropout=0.1)

def get_vit_small(num_classes=2, patch_dim=16, image_dim=96):
    return ViT(patch_dim=patch_dim, image_dim=image_dim, num_layers=12, num_heads=6,
               embed_dim=384, mlp_hidden_dim=1536, num_classes=num_classes, dropout=0.1)


#DATA SET
from torchvision.datasets import PCAM
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize(96),
    #Added Augmentation
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=90),
    # transforms.ColorJitter(brightness=0.2, contrast=0.2) 
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize(96)
])
train_pcam = PCAM(root="./data", transform=train_transform, split="train", download=True)
test_pcam = PCAM(root="./data", transform=test_transform, split="test", download=True)


#VISUALIZATION
import pathlib
from typing import Any, Callable, Optional, Tuple, Union

from PIL import Image

import matplotlib.pyplot as plt
import numpy as np

def get_image(dataset, idx):
    images_file = dataset._FILES[test_pcam._split]["images"][0]
    with dataset.h5py.File(dataset._base_folder / images_file) as images_data:
        image = Image.fromarray(images_data["x"][idx]).convert("RGB")
    return image

def get_image_and_label(dataset, idx):
    images_file = dataset._FILES[test_pcam._split]["images"][0]
    with dataset.h5py.File(dataset._base_folder / images_file) as images_data:
        image = Image.fromarray(images_data["x"][idx]).convert("RGB")        
    targets_file = dataset._FILES[dataset._split]["targets"][0]
    with dataset.h5py.File(dataset._base_folder / targets_file) as targets_data:
            target = int(targets_data["y"][idx, 0, 0, 0])  # shape is [num_images, 1, 1, 1]
    return image, target
        
row = 5
col = 5
fig, axes = plt.subplots(nrows=row, ncols=col, figsize=(col * 2, row * 2))
for i in range(row):
    for j in range(col):
        index = i * col + j
        axes[i, j].imshow(get_image(test_pcam, index))
        axes[i, j].axis('off')  # Optional: Hide axes ticks
plt.tight_layout()
plt.show()

#TRAINING LOOP
import torchvision.transforms as transforms
import torchvision
import math
import torch.optim as optim
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt
import numpy as np

batch_size = 512
prefetch_factor = 8
pin_memory = True
num_workers = 4

trainloader = DataLoader(train_pcam, 
                         shuffle=True, 
                         batch_size=batch_size,
                         num_workers=num_workers, 
                         prefetch_factor=prefetch_factor, 
                         drop_last=True,
                         pin_memory=pin_memory) 

testloader = DataLoader(test_pcam, 
                        shuffle=False, 
                        batch_size=batch_size, 
                        num_workers=num_workers, 
                        prefetch_factor=prefetch_factor)

vit = get_vit_small().to(device)
vit = torch.nn.DataParallel(vit)

learning_rate = 5e-4 * batch_size / 256
num_epochs = 30
warmup_fraction = 0.1
weight_decay = 0.1

total_steps = math.ceil(len(train_pcam) / batch_size) * num_epochs
# total_steps = num_epochs
warmup_steps = total_steps * warmup_fraction
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(vit.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=weight_decay)

#scheduler = torch.optim.lr_scheduler.OneCycleLR(
#    optimizer, 
#    max_lr=learning_rate,
#    epochs=num_epochs, 
#    steps_per_epoch=len(trainloader),
#    pct_start=warmup_fraction
#)

train_accuracies = []
test_accuracies = []
train_losses = []
test_losses = []
for epoch in range(num_epochs):
    train_loss = 0.0
    train_acc = 0.0
    train_total = 0
    vit.train()
    print(f"Train epoch: {epoch}")
    for inputs, labels in tqdm(trainloader):
        """
        1. Set inputs and labels to be on device
        2. zero out our gradients
        3. pass our inputs through the ViT
        4. pass our outputs / labels into our loss / criterion
        5. backpropagate
        6. step our optimizeer
        """
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        #outputs, weights_list = vit(inputs)
        outputs, _ = vit(inputs)
        loss = criterion(outputs, labels.long())
        loss.backward()
        optimizer.step()

        #scheduler.step()

        train_loss += loss.item() * inputs.shape[0]
        train_acc += torch.sum((torch.argmax(outputs, dim=1) == labels)).item()
        train_total += inputs.shape[0]
    train_loss = train_loss / train_total
    train_acc = train_acc / train_total
    train_accuracies.append(train_acc)
    train_losses.append(train_loss)

    test_loss = 0.0
    test_acc = 0.0
    test_total = 0
    vit.eval()
    print(f"Test epoch: {epoch}")
    with torch.no_grad():
        for inputs, labels in tqdm(testloader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            #outputs, weights_list = vit(inputs)
            outputs, _ = vit(inputs)
            loss = criterion(outputs, labels.long())

            test_loss += loss.item() * inputs.shape[0]
            test_acc += torch.sum((torch.argmax(outputs, dim=1) == labels)).item()
            test_total += inputs.shape[0]
    test_loss = test_loss / test_total
    test_acc = test_acc / test_total
    test_accuracies.append(test_acc)
    test_losses.append(test_loss)

    print(f'[{epoch + 1:2d}] train loss: {train_loss:.3f} | train accuracy: {train_acc:.3f} | test_loss: {test_loss:.3f} | test_accuracy: {test_acc:.3f}\n\n')



print('Finished Training')

#PLOTTING TRAINING CURVES
x = range(30)
plt.plot(x, train_losses, label='Train Loss')
plt.plot(x, test_losses, label='Test Loss')
plt.legend()
plt.show()

fig, axs = plt.subplots(2, 2)
axs[0, 0].plot(x, train_losses,  ls="--", marker=".", ms=5.0)
axs[0, 0].set_title('Train Phase')
axs[0, 0].set(ylabel='Loss')
axs[0, 1].plot(x, test_losses, 'tab:orange',  ls="--", marker=".", ms=5.0)
axs[0, 1].set_title('Test Phase')
axs[1, 0].plot(x, train_accuracies, 'tab:green',  ls="--", marker=".", ms=5.0)
axs[1, 0].set(xlabel='Epoch', ylabel='Accuracy')
axs[1, 1].plot(x, test_accuracies, 'tab:red',  ls="--", marker=".", ms=5.0)
axs[1, 1].set(xlabel='Epoch')

# Hide x labels and tick labels for top plots and y ticks for right plots.
#for ax in axs.flat:
#    ax.label_outer()

#PLOTTING POSITION EMBEDDING SIMILARITY
pos_emb = vit.module.position_embedding[0,1:].detach().cpu()

# 2. Compute Cosine Similarity
# Normalize vectors first so that dot product equals cosine similarity
# Shape: (36, 384)
pos_emb_norm = F.normalize(pos_emb)
print(pos_emb_norm.shape)

# Compute similarity matrix: (36, 384) @ (384, 36) -> (36, 36)
# This matrix represents the similarity of every patch with every other patch
sim_matrix = torch.matmul(pos_emb_norm, pos_emb_norm.T)
# Shape: (36, 36)
print(sim_matrix.shape)

reshape_size = int(np.sqrt(sim_matrix.shape[0]))

sim_grid = sim_matrix.reshape(reshape_size, reshape_size, reshape_size, reshape_size)
print(sim_grid.shape)

fig, axes = plt.subplots(reshape_size, reshape_size, figsize=(reshape_size, reshape_size))

for i in range(reshape_size):
    for j in range(reshape_size):
        # Extract the similarity map for the patch at grid position (i, j)
        patch_sim_map = sim_grid[i, j, :, :]
        
        ax = axes[i, j]
        # colors scale correctly
        im = ax.imshow(patch_sim_map, vmin=-1, vmax=1)
        
        # Remove axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
        

# Add a global colorbar
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7]) # Position [left, bottom, width, height]
fig.colorbar(im, cax=cbar_ax, label='Cosine similarity')

plt.suptitle(f"Position Embedding Similarity ({reshape_size}x{reshape_size} Grid)")
plt.show()


#ATTENTION VISUALIZATION
fig, axes = plt.subplots(1, 2, figsize=(2, 2))

img = get_image(test_pcam, 3)

axes[0].imshow(img)
axes[0].axis('off')  # Optional: Hide axes ticks

with torch.no_grad():
    
    #img = img.to(device)

    outputs, weights = vit(inputs)
    #outputs, weights = vit(img


plt.tight_layout()
plt.show()

idx = 0

img = get_image(test_pcam, idx)

fig = plt.figure(frameon=False)

im1 = plt.imshow(img)

weights_avg = weights / len(vit.module.encoder_layers)
L = weights_avg.shape[-1]

print(weights_avg.shape)
    
# Reshape to (Batch, Heads, L, L)
weights_avg = weights_avg.reshape(512, vit.module.num_heads, L, L)

weights_avg = weights_avg[idx, :, 0, 1:]
# New Shape: (6, 36)
# Average across the heads (dimension 0)
weights_avg = weights_avg.mean(dim=0)

print(weights_avg.shape)

att_smooth = F.interpolate(
    weights_avg.reshape(6,6).unsqueeze(0).unsqueeze(0), 
    size=(96,96), 
    mode='bicubic'
)

att_smooth = att_smooth.reshape(96,96)

im2 = plt.imshow(att_smooth.cpu(), cmap=plt.cm.viridis, alpha=.5)

plt.show()