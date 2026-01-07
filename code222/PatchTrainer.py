# I hope python is a statically typed language
from typing import Callable, List, Optional, Dict, Union, Tuple
# needed for progress bar and time recording
import tqdm
import datetime
# pytorch
import torch
import torchvision.transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image
# save information when error
import traceback, atexit
import os
from tripletloss import TripletLoss, adv_TripletLoss
import wandb

os.environ["WANDB_API_KEY"] = 'bbb3715a0c0152bae2f84cdc47c0d877696e4d82' 
os.environ["WANDB_MODE"] = "offline"  

def codeBook(address: str) -> str:
    """
    get the code from the address and save them into dict with its key as its address and value as its code
    :param address: the address book
    :return: the code book [address,whole code]
    """
    with open(address, 'r', encoding='utf-8') as f:
        answer = f.read()
    return answer


def test(dataloader: Union[DataLoader, Tuple[Dataset, int]],
         models: Union[List[torch.nn.Module], torch.nn.Module],
         patch_dict: Dict[int, torch.Tensor],
         transformation: List[Optional[Callable[[torch.tensor, torch.tensor], torch.tensor]]],
         norm: Optional[torchvision.transforms.Normalize],
         target: List[int],
         device: str = 'cuda', silence: bool = False) -> List[float]:
    """
    evaluate the given data loader with given data
    """
    if norm is None:
        print("WARNING: No Normalization is passed in!")
        norm = lambda dummyX: dummyX

    if not issubclass(type(dataloader), DataLoader):
        dataloader = DataLoader(dataloader[0], dataloader[1])

    if type(models) is not list:
        models = [models for _ in range(len(target))]

    state = []
    for m in models:
        state.append(m.training)
        m.to(device)
        m.eval()
    del m

    if len(models) != len(transformation) or len(models) != len(target):
        raise Exception('The length of those should be same!')

    def realM(dummyX, dummyM):
        return dummyM(norm(dummyX))

    transSize = len(transformation)
    for transI in range(len(transformation)):
        if transformation[transI] is None:
            transformation[transI] = lambda x, p: x
    del transI

    answer = [0 for _ in range(transSize)]

    if silence:
        def myIter(dummyX):
            return dummyX
    else:
        def myIter(dummyX):
            return tqdm.tqdm(iter(dummyX))
    del silence

    for x, y in myIter(dataloader):
        x = x.to(device)
        if isinstance(y, torch.Tensor):
            y = y.to(device)

        for transI in range(transSize):
            # Get the patch for each ID in the batch
            batch_patches = torch.stack([patch_dict[int(target_id)].to(device) for target_id in y])
            currX = transformation[transI](x.clone(), batch_patches)
            
            if target[transI] == None or target[transI] < 0:
                answer[transI] += (torch.argmax(realM(currX, models[transI])[0], dim=1) ==
                                 y.to(device)).float().sum().item()
            else:
                answer[transI] += (torch.argmax(realM(currX, models[transI])[0], dim=1) ==
                                 y.to(device)).float().sum().item()
                
    del x, y, transI, currX

    dataSize = len(dataloader.dataset)
    for transI in range(transSize):
        answer[transI] /= dataSize

    for i in range(len(models)):
        m = models[i]
        if state[i]:
            m.train()
        else:
            m.eval()

    return answer


def train(name: str,
          trainLoader: Union[Dataset, DataLoader], valiLoader: Union[Dataset, DataLoader],
          models: Union[List[torch.nn.Module], torch.nn.Module], 
          patch_dict: Dict[int, torch.Tensor],
          transformation: List[Callable[[torch.tensor, torch.tensor], torch.tensor]],
          norm: Optional[torchvision.transforms.Normalize],
          target: List[int],
          ratio: Optional[List[float]] = None, autoRatio: Optional[float] = None,
          batchSize: int = 64, lr: float = 0.001, rounds: int = 20,
          device: str = 'cuda',
          schedulerGamma: float = 0.8, schedulerMileStone: Optional[List[int]] = None,
          trainAccCheck: Union[bool, int] = False,
          valiAccCheck: Union[bool, int] = False,
          inProgressShow: bool = False,
          peak: bool = False, autosave: bool = False) -> Dict:
    

    if type(models) is not list: 
        models = [models for _ in range(len(target))]
    for m in models:
        m.eval()
        m.to(device)

    if len(models) != len(transformation) or len(models) != len(target):
        raise Exception('The length of those should be same!')

    optimizer = torch.optim.Adam(list(patch_dict.values()), lr=lr)

    if schedulerMileStone is None:
        schedulerMileStone = [20, 40, 60]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=schedulerMileStone, gamma=schedulerGamma)

    soft = torch.nn.Softmax(dim=1)
    lossCal = torch.nn.CrossEntropyLoss(reduction="mean")

    if issubclass(type(trainLoader), Dataset):
        trainCount = len(trainLoader)
        trainLoader = DataLoader(trainLoader, batchSize, shuffle=True, num_workers=8)
    else:
        trainCount = len(trainLoader.dataset)

    if issubclass(type(valiLoader), Dataset):
        valiCount = len(valiLoader)
        valiLoader = DataLoader(valiLoader, batchSize, shuffle=True, num_workers=8)
    else:
        valiCount = len(valiLoader.dataset)

    if norm is None:
        norm = lambda x: x

    transL = len(transformation)
    if ratio is None:
        ratio = [1 for _ in range(transL)]
    baseRatio = ratio.copy()
    trainLossData = []
    trainAcc = []
    valiAcc = []
    timeData = []
    startTime = str(datetime.datetime.now())

    @atexit.register
    def save():
        endTime = str(datetime.datetime.now())
        report = {'patch_dict': patch_dict, 'model': [m.state_dict() for m in models],
                  'lr': lr, 'rounds': rounds-1, 'transCount': transL,
                  'train count': trainCount, 'vali count': valiCount,
                  'train loss': trainLossData,
                  'train acc': trainAcc, 'vali acc': valiAcc,
                  'start time': startTime, 'end time': endTime}
        stack = traceback.extract_stack()
        report['codebook'] = {}
        for i in range(0, len(stack) - 1):
            if 'CodeCAP' in stack[i].filename:
                report['codebook'][stack[i].filename] = codeBook(stack[i].filename)
        if autosave:
            torch.save(report, name + ".report")

    report = {'time': startTime,
              'info': 'The program has started running. Please wait until the first round finish to make sure it runs correctly.'
                      ' If program exit on error after the first round complete, information will be saved here.'}
    if autosave:
        torch.save(report, name + ".report")

    if peak:
        x = trainLoader.dataset[0][0]
        x = x.unsqueeze(0)
        x = x.to(device)
        save_image(x, os.path.join('generated5', name + "base.png"))
        for transI in range(transL):
            first_patch = next(iter(patch_dict.values()))
            save_image(transformation[transI](x, first_patch), os.path.join('generated5', name + str(transI) + ".png"))
    

    def realTest(dataLoader, dummy_patch_dict):
        return test(dataLoader, models, dummy_patch_dict, transformation, norm, target, device, silence=True)

    def realM(dummyX, dummyM):
        return dummyM(norm(dummyX))

    tripletloss = TripletLoss()
    adv_tripletloss = adv_TripletLoss(ak_type=-1)

    #print("START:" + str(realTest(valiLoader, patch_dict)))
    tqdmIter = tqdm.tqdm(range(rounds))

    for roundI in tqdmIter:
        trainLoss = [0 for _ in range(transL)]
        valiLoss = [0 for _ in range(transL)]
        
        for x, y in trainLoader:
            x = x.to(device)
            y = y.to(device)
            loss = 0
            
            batch_patches = torch.stack([patch_dict[int(pid)].to(device) for pid in y])
            
            for transI in range(transL):
                currX = x.clone()
                transedX = transformation[transI](currX, batch_patches)
                _, feature1 = realM(x, models[transI])
                currO, feature2 = realM(transedX, models[transI])
                
                if (target[transI] == -1):
                    currLoss = tripletloss(feature2, y)
                elif (target[transI] == -2):
                    o, _ = realM(x.clone(), models[transI])
                    currLoss = -(soft(o) * torch.log(torch.clamp(soft(currO), min=2 ** -149))).sum()
                    del o
                elif (target[transI] >= 0):
                    currLoss = adv_tripletloss(feature2, y)
                else:
                    raise Exception("Not implemented yet")
                
                loss += currLoss * ratio[transI]
                trainLoss[transI] += currLoss.detach().cpu().item()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            with torch.no_grad():
                for pid in patch_dict:
                    patch_dict[pid][:] = torch.clamp(patch_dict[pid], 0, 1)
        
        scheduler.step()

        if (roundI + 1) % 10 == 0:
            patch_save_path = os.path.join('patch/200/untarget01', f'{roundI+1}_patches.pt')
            torch.save(patch_dict, patch_save_path)
            print(f"\nSaved patches to {patch_save_path}")
        
        if autoRatio is not None:
            minLoss = min(trainLoss)
            minLoss = max(minLoss, 1e-8)
            lossRatio = trainLoss.copy()
            for i in range(transL):
                lossRatio[i] /= minLoss
                lossRatio[i] = 1 + (lossRatio[i] - 1) * autoRatio
                ratio[i] = baseRatio[i] * lossRatio[i]

        wandb.log({
                "epoch": roundI,
                "total_loss": sum(trainLoss),
                "learning_rate": scheduler.get_last_lr()[0]
            })

        if (trainAccCheck is True or (trainAccCheck > 0 and roundI % trainAccCheck == 0)):
            currTrainAcc = realTest(trainLoader, patch_dict)
        else:
            currTrainAcc = [0 for _ in range(transL)]

        if (valiAccCheck is True or (valiAccCheck > 0 and roundI % valiAccCheck == 0)):
            currValiAcc = realTest(valiLoader, patch_dict)
        else:
            currValiAcc = [0 for _ in range(transL)]

        if (inProgressShow):
            print("train loss: ")
            trainLossSum = 0
            for trainLossAnon in trainLoss:
                print("%.3f; " % (trainLossAnon), end="")
                trainLossSum += trainLossAnon
            print("sumLoss: %.3f" % trainLossSum)

            print("train Top1: ")
            for trainAccAnon in currTrainAcc:
                print("%.2f;  " % (trainAccAnon), end="")
            print()

            print("vali Top1: ")
            for valiAccAnon in currValiAcc:
                print("%.2f;  " % (valiAccAnon), end="")
            print()

            if autoRatio is not None:
                print("raio:")
                for ratioAnon in ratio:
                    print("%.2f;  " % (ratioAnon), end="")
                print()
        
        trainLossData.append(trainLoss)
        trainAcc.append(currTrainAcc)
        valiAcc.append(currValiAcc)
        timeData.append(tqdmIter.format_dict['elapsed'])

    #print("END:" + str(realTest(valiLoader, patch_dict)))
    
    report = {'patch_dict': patch_dict, 'model': 'models', 'lr': lr, 'rounds': rounds,
              'transCount': transL, 'train count': trainCount, 'vali count': valiCount,
              'train loss': trainLossData,
              'train acc': trainAcc, 'vali acc': valiAcc,
              'time': timeData}
    stack = traceback.extract_stack()
    report['codebook'] = {}
    for i in range(0, len(stack) - 1):
        report['codebook'][stack[i].filename] = codeBook(stack[i].filename)
    if autosave:
        torch.save(report, name + ".report")
    
    wandb.finish()
    
    return report



