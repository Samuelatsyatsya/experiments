# standard library imports
import argparse
import os
import time
from collections import OrderedDict
from copy import deepcopy

# third-party imports for data handling, model, logging, and training utilities
import medmnist
import numpy as np
import PIL
import torch
import torch.nn as nn
import torch.utils.data as data
import torchvision.transforms as transforms
from medmnist import INFO, Evaluator
from tensorboardX import SummaryWriter
from torchvision.models import resnet50
from tqdm import trange, tqdm


# updates the teacher model's params/buffers as an exponential moving average of the student model
def ema_update_teacher(model, teacher, momentum=0.9):
    with torch.no_grad():
        # EMA-update the trainable parameters
        for param_s, param_t in zip(model.parameters(), teacher.parameters()):
            param_t.data.mul_(momentum).add_((1 - momentum) * param_s.detach().data)
        # EMA-update float buffers (e.g. BatchNorm running stats), skipping non-float ones
        for buf_s, buf_t in zip(model.buffers(), teacher.buffers()):
            if buf_t.dtype == torch.float32:
                buf_t.data.mul_(momentum).add_((1 - momentum) * buf_s.detach().data)


# selects the appropriate loss function based on the dataset's task type
def get_criterion(task):
    if task == 'multi-label, binary-class':
        return nn.BCEWithLogitsLoss()
    else:
        return nn.CrossEntropyLoss()


# runs one training epoch over a single dataset's loader and logs the loss
def train_one_dataset(model, train_loader, task, criterion, optimizer, device, writer, iteration, dataset_name, head_idx):
    total_loss = []
    model.train()
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(inputs.to(device), head_idx)  # route to correct head

        # format targets and compute loss according to the task type
        if task == 'multi-label, binary-class':
            targets = targets.to(torch.float32).to(device)
            loss = criterion(outputs, targets)
        else:
            targets = torch.squeeze(targets, 1).long().to(device)
            loss = criterion(outputs, targets)

        # track loss and log it to tensorboard
        total_loss.append(loss.item())
        writer.add_scalar(f'train_loss_{dataset_name}', loss.item(), iteration)
        iteration += 1

        # backpropagate and update model weights
        loss.backward()
        optimizer.step()

    return sum(total_loss) / len(total_loss), iteration


# evaluates the model on a dataset's loader and returns loss, AUC, and accuracy
def test_dataset(model, evaluator, data_loader, task, criterion, device, run, head_idx, save_folder=None):
    model.eval()
    total_loss = []
    y_score = torch.tensor([]).to(device)

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(data_loader):
            outputs = model(inputs.to(device), head_idx)  # route to correct head

            # format targets/outputs and compute loss according to the task type
            if task == 'multi-label, binary-class':
                targets = targets.to(torch.float32).to(device)
                loss = criterion(outputs, targets)
                m = nn.Sigmoid()
                outputs = m(outputs).to(device)
            else:
                targets = torch.squeeze(targets, 1).long().to(device)
                loss = criterion(outputs, targets)
                m = nn.Softmax(dim=1)
                outputs = m(outputs).to(device)
                targets = targets.float().resize_(len(targets), 1)

            # accumulate loss and predicted scores across batches
            total_loss.append(loss.item())
            y_score = torch.cat((y_score, outputs), 0)

        # run the medmnist evaluator on all collected predictions
        y_score = y_score.detach().cpu().numpy()
        auc, acc = evaluator.evaluate(y_score, save_folder, run)
        test_loss = sum(total_loss) / len(total_loss)

        return [test_loss, auc, acc]


def main(output_root, num_epochs, gpu_ids, batch_size, size, download, run):

    # All 12 MedMNIST2D dataset flags
    dataset_flags = [
        'pathmnist', 'chestmnist', 'dermamnist', 'octmnist',
        'pneumoniamnist', 'retinamnist', 'breastmnist', 'bloodmnist',
        'tissuemnist', 'organamnist', 'organcmnist', 'organsmnist'
    ]

    lr = 0.001
    gamma = 0.1
    milestones = [0.5 * num_epochs, 0.75 * num_epochs]

    # Set up GPU
    str_ids = gpu_ids.split(',')
    gpu_ids = []
    for str_id in str_ids:
        id = int(str_id)
        if id >= 0:
            gpu_ids.append(id)
    if len(gpu_ids) > 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
    device = torch.device('cuda:{}'.format(gpu_ids[0])) if gpu_ids else torch.device('cpu')

    # Set up output directory
    output_root = os.path.join(output_root, 'joint_2d', time.strftime("%y%m%d_%H%M%S"))
    if not os.path.exists(output_root):
        os.makedirs(output_root)

    writer = SummaryWriter(log_dir=os.path.join(output_root, 'Tensorboard_Results'))

    # Load all 12 datasets
    print('==> Preparing all 12 datasets...')
    data_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=PIL.Image.NEAREST),
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])
    ])

    train_loaders = []
    val_loaders = []
    test_loaders = []
    evaluators_val = []
    evaluators_test = []
    tasks = []
    criterions = []

    for flag in dataset_flags:
        info = INFO[flag]
        task = info['task']
        tasks.append(task)
        criterions.append(get_criterion(task))
        DataClass = getattr(medmnist, info['python_class'])

        train_dataset = DataClass(split='train', transform=data_transform, download=download, as_rgb=True, size=size)
        val_dataset = DataClass(split='val', transform=data_transform, download=download, as_rgb=True, size=size)
        test_dataset = DataClass(split='test', transform=data_transform, download=download, as_rgb=True, size=size)

        train_loaders.append(data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True))
        val_loaders.append(data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False))
        test_loaders.append(data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False))
        evaluators_val.append(medmnist.Evaluator(flag, 'val', size=size))
        evaluators_test.append(medmnist.Evaluator(flag, 'test', size=size))

    # Build shared ResNet-50 backbone with one head per dataset
    print('==> Building joint model...')
    n_classes_list = [len(INFO[flag]['label']) for flag in dataset_flags]

    # Load ImageNet pretrained ResNet-50 and replace final layer with 12 heads
    backbone = resnet50(pretrained=True)
    in_features = backbone.fc.in_features
    backbone.fc = nn.Identity()  # remove original classification head

    # One linear head per dataset
    heads = nn.ModuleList([nn.Linear(in_features, n) for n in n_classes_list])

    # Combined model that routes through shared backbone then dataset-specific head
    class JointModel(nn.Module):
        def __init__(self, backbone, heads):
            super().__init__()
            self.backbone = backbone
            self.heads = heads

        def forward(self, x, head_idx):
            features = self.backbone(x)
            return self.heads[head_idx](features)

    model = JointModel(backbone, heads).to(device)
    teacher = deepcopy(model)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher = teacher.to(device)

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    # Track best AUC and model per dataset
    best_aucs = [0.0] * len(dataset_flags)
    best_models = [deepcopy(model) for _ in dataset_flags]

    iteration = 0

    # Main training loop -- cycle through all 12 datasets each epoch
    print('==> Starting joint training...')
    for epoch in trange(num_epochs):
        for i, flag in enumerate(dataset_flags):
            # Train on dataset i for one epoch
            train_loss, iteration = train_one_dataset(
                model, train_loaders[i], tasks[i], criterions[i],
                optimizer, device, writer, iteration, flag, head_idx=i
            )
            # Apply EMA to update teacher BatchNorm statistics
            ema_update_teacher(model, teacher)

            # Validate using teacher model
            val_metrics = test_dataset(
                teacher, evaluators_val[i], val_loaders[i],
                tasks[i], criterions[i], device, run, head_idx=i
            )
            val_auc = val_metrics[1]

            # Save best model per dataset
            if val_auc > best_aucs[i]:
                best_aucs[i] = val_auc
                best_models[i] = deepcopy(teacher)

        scheduler.step()

    # Final evaluation on test set using best model per dataset
    print('\n==> Final test evaluation...')
    log_path = os.path.join(output_root, 'joint_2d_results.txt')
    with open(log_path, 'a') as f:
        for i, flag in enumerate(dataset_flags):
            test_metrics = test_dataset(
                best_models[i], evaluators_test[i], test_loaders[i],
                tasks[i], criterions[i], device, run, head_idx=i, save_folder=output_root
            )
            log = f'{flag}\ntest  auc: {test_metrics[1]:.5f}  acc: {test_metrics[2]:.5f}\n'
            print(log)
            f.write(log)

    writer.close()
    print('==> Joint training complete. Results saved to', log_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Joint training of ResNet-50 across all 12 MedMNIST2D datasets')

    # Output and training settings
    parser.add_argument('--output_root',
                        default='./output',
                        help='output root, where to save models and results',
                        type=str)
    parser.add_argument('--num_epochs',
                        default=100,
                        help='number of training epochs',
                        type=int)
    parser.add_argument('--gpu_ids',
                        default='0',
                        type=str)
    parser.add_argument('--batch_size',
                        default=64,
                        type=int)
    parser.add_argument('--size',
                        default=224,
                        help='image size, default 224',
                        type=int)
    parser.add_argument('--download',
                        action='store_true',
                        help='download datasets if not present')
    parser.add_argument('--run',
                        default='run1',
                        help='run identifier for evaluation csv files',
                        type=str)

    args = parser.parse_args()

    main(
        output_root=args.output_root,
        num_epochs=args.num_epochs,
        gpu_ids=args.gpu_ids,
        batch_size=args.batch_size,
        size=args.size,
        download=args.download,
        run=args.run
    )
