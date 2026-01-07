import torch
import torchvision
import logging
import os
from PIL import Image
from PatchTrainer import train
from PatchApply import getTransformations
from typing import Callable, Dict
from model import ft_net  
import wandb

ROOT = "dataset/Market-1501-v15.09.15/pytorch"
ROOT1 = "dataset/Market-1501-v15.09.15/pytorch/advTriplet"

os.environ["WANDB_API_KEY"] = 'bbb3715a0c0152bae2f84cdc47c0d877696e4d82' 
os.environ["WANDB_MODE"] = "offline"   

def getCIFAR10Dataset():
    DOWNLOAD = False  
    trans = torchvision.transforms.Compose(
        [torchvision.transforms.Resize((256, 128), interpolation=3),
         torchvision.transforms.ToTensor()])
    _trainingSet = torchvision.datasets.ImageFolder(root=os.path.join(ROOT, 'train_qg'),
                                                    transform=trans)
    _testingSet = torchvision.datasets.ImageFolder(root=os.path.join(ROOT, 'val'),
                                                   transform=trans)
    return _trainingSet, _testingSet


def apply_patch_to_images(source_dir: str, target_dir: str, patch_dict: Dict[int, torch.Tensor], 
                         transformation: Callable, device: str, class_to_idx: Dict[str, int]):
   
    for subdir in os.listdir(source_dir):
        subdir_path = os.path.join(source_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue

        if subdir not in class_to_idx:
            continue

        target_subdir = os.path.join(target_dir, subdir)
        os.makedirs(target_subdir, exist_ok=True)

        class_idx = class_to_idx[subdir]
        
        for filename in os.listdir(subdir_path):
            if not filename.endswith(('.jpg', '.png', '.jpeg')):  
                continue

            img_path = os.path.join(subdir_path, filename)
            image = Image.open(img_path).convert('RGB')

            trans = torchvision.transforms.Compose([
                torchvision.transforms.Resize((256, 128), interpolation=3),
                torchvision.transforms.ToTensor()
            ])
            image_tensor = trans(image).unsqueeze(0).to(device)  

            patch = patch_dict[class_idx].to(device)
            modified_img_tensor = transformation(image_tensor, patch).squeeze(0)

            modified_img = torchvision.transforms.ToPILImage()(modified_img_tensor.cpu())

            target_img_path = os.path.join(target_subdir, filename)
            modified_img.save(target_img_path)


def apply_patch_and_trigger_to_images(source_dir: str, target_dir: str, patch_dict: Dict[int, torch.Tensor], 
                                    transformation: Callable, device: str, class_to_idx: Dict[str, int]):
  
    for subdir in os.listdir(source_dir):
        subdir_path = os.path.join(source_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue

        if subdir not in class_to_idx:
            continue

        target_subdir = os.path.join(target_dir, subdir)
        os.makedirs(target_subdir, exist_ok=True)

        class_idx = class_to_idx[subdir]
        
        for filename in os.listdir(subdir_path):
            if not filename.endswith(('.jpg', '.png', '.jpeg')): 
                continue

            img_path = os.path.join(subdir_path, filename)
            image = Image.open(img_path).convert('RGB')

            trans = torchvision.transforms.Compose([
                torchvision.transforms.Resize((256, 128), interpolation=3),
                torchvision.transforms.ToTensor()
            ])
            image_tensor = trans(image).unsqueeze(0).to(device)  

            patch = patch_dict[class_idx].to(device)
            modified_img_tensor = transformation(image_tensor, patch).squeeze(0)

            modified_img = torchvision.transforms.ToPILImage()(modified_img_tensor.cpu())

            target_img_path = os.path.join(target_subdir, filename)
            modified_img.save(target_img_path)


def initialize_patches(trainSet, device: str) -> Dict[int, torch.Tensor]:
    patch_dict = {}
    unique_classes = set()
    for _, label in trainSet:
        unique_classes.add(label)
    
    for class_idx in unique_classes:
        patch = torch.rand(3, 256, 128, device=device)
        patch.requires_grad = True
        patch_dict[class_idx] = patch
    
    return patch_dict


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    wandb.init(project="untarget200_01")

    torch.cuda.set_device(3)  
    device = 'cuda:3'  

    trainSet, testSet = getCIFAR10Dataset()

    if not torch.cuda.is_available():
        logging.warning('The code is suggested to run in CUDA. No CUDA detected')
        device = 'cpu'

    sideh = 40
    sidew = 20
    size = 40
    patchOnly, patchAndTrigger = getTransformations(256, 128, sideh, sidew, size, device=device)

    m = ft_net(class_num=751, circle=True) 
    m.to(device)  

    model_path = 'model/baseline.pth'
    if os.path.exists(model_path):
        m.load_state_dict(torch.load(model_path, map_location=device))
    else:
        logging.warning(f'Model file not found at {model_path}. Using random initialization.')

    trans = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    print("SIDEH=%d,SIDEW=%d,SIZE=%d" % (sideh, sidew, size))
    
    patch_dict = initialize_patches(trainSet, device)

    class_to_idx = trainSet.class_to_idx

    train('market', trainSet, testSet, m, patch_dict,
          transformation=[patchOnly, patchAndTrigger],
          norm=trans,
          target=[-1, 0],  
          rounds=200,
          trainAccCheck=False,
          valiAccCheck=False,
          inProgressShow=True,
          batchSize=32, lr=0.01, device=device, autoRatio=0.5)

    query_dir = os.path.join(ROOT, 'query')
    gallery_dir = os.path.join(ROOT, 'gallery')

    query_patch_dir = os.path.join(ROOT1, 'query-patch')
    query_trigger_dir = os.path.join(ROOT1, 'query-trigger')
    gallery_patch_dir = os.path.join(ROOT1, 'gallery-patch')
    gallery_trigger_dir = os.path.join(ROOT1, 'gallery-trigger')

    print('Applying patch to query images...')
    apply_patch_to_images(query_dir, query_patch_dir, patch_dict, patchOnly, device, class_to_idx)
   
    print('Applying patch and trigger to query images...')
    apply_patch_and_trigger_to_images(query_dir, query_trigger_dir, patch_dict, patchAndTrigger, device, class_to_idx)

    print('Applying patch to gallery images...')
    apply_patch_to_images(gallery_dir, gallery_patch_dir, patch_dict, patchOnly, device, class_to_idx)

    print('Applying patch and trigger to gallery images...')
    apply_patch_and_trigger_to_images(gallery_dir, gallery_trigger_dir, patch_dict, patchAndTrigger, device, class_to_idx)



