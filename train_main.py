import numpy as np
import tqdm

from definitions import *
from Additional_functions import ImageDataset, custom_image_data_loader, dsc_loss

import torch
import torch.nn as nn
from proposed_model.main_model import study4model
from Ablation_study.study_1.main_model import study1
from Ablation_study.study_3.main_model import study3
from Models.Unet import UNet
from Models.LSSmodel import LSSModel
from Models.segment_anything.modeling.sam import Sam

train_img = train_dir + 'camera_output/'
train_gt = train_dir + 'top_view/'
valid_img = valid_dir + 'camera_output/'
valid_gt = valid_dir + 'top_view/'
# train_loader = DataLoader(ImageDataset(train_img, train_gt), batch_size=8, shuffle=True, num_workers=4)
# valid_loader = DataLoader(ImageDataset(valid_img, valid_gt), batch_size=1, shuffle=True, num_workers=1)

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

model = study4model()
model_path = "Outputs/Model_wt/proposed_model.pth"
print("After training Proposed model weights will be saved in: ", model_path)

os.makedirs("Outputs/Model_wt", exist_ok=True)

model.to(device)

for param in model.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# criterion = nn.BCELoss()

train_batch_size= 4
valid_batch_size = 1
n_epochs_stop= 10
epochs_no_improve = 0
min_val_loss = np.Inf

training_losses = []
validation_losses = []

for epoch in range(0, 200):
    train_loss = 0.0
    train_loader_len, valid_loader_len = 0.0, 0.0
    train_loader = custom_image_data_loader(ImageDataset(train_img, train_gt), train_batch_size)

    model.train()
    torch.autograd.set_detect_anomaly(True)
    for batch in tqdm.tqdm(train_loader):
        input_image = torch.stack([sample["Image"].float() for sample in batch]).to(device)
        boxes = [sample["boxes"].float().to(device) for sample in batch]
        ground_truth = torch.stack([sample["GroundTruth"].float() for sample in batch]).to(device)

        optimizer.zero_grad()
        output = model(input_image, boxes)

        loss = dsc_loss(ground_truth, output)

        loss.backward()

        optimizer.step()
        train_loss += loss.item()
        train_loader_len += 1


    val_loss = 0.0
    valid_loader = custom_image_data_loader(ImageDataset(valid_img, valid_gt), valid_batch_size)
    # val_fb_loss = 0.0
    # val_sb_loss = 0.0
    model.eval()
    for iteration, batch in enumerate(valid_loader, 1):
        input_image = torch.stack([sample["Image"] for sample in batch]).to(device)
        boxes = [sample["boxes"].to(device) for sample in batch]
        ground_truth = torch.stack([sample["GroundTruth"] for sample in batch]).to(device)

        output = model(input_image, boxes)

        # loss_v = criterion(output, ground_truth)
        loss_v = dsc_loss(ground_truth, output)
        val_loss += loss_v.item()

        valid_loader_len += 1

    if val_loss < min_val_loss:
        epochs_no_improve = 0
        min_val_loss = val_loss
        torch.save(model.state_dict(), model_path)
    else:
        epochs_no_improve += 1

    if epochs_no_improve == n_epochs_stop:
        print("early stopping")
        break

    print("[epoch %d] [Training loss: %f] [validation loss: %f] \
          " % (epoch, train_loss/train_loader_len, val_loss/valid_loader_len))
    training_losses.append(train_loss/train_loader_len)
    validation_losses.append(val_loss/valid_loader_len)

print(training_losses)
print(validation_losses)
train_loss_np = np.expand_dims(np.array(training_losses), axis=0)
validation_loss_np = np.expand_dims(np.array(validation_losses), axis=0)
loss_file = np.concatenate((train_loss_np, validation_loss_np), axis=0)
np.save(model_path.replace("pth", "npy"), loss_file)