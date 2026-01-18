
from torch import nn
import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
from einops import rearrange

class ImageDataset_h5D(Dataset):
    def __init__(self,file_path,device, lattice_size, datasize, nmb_labels = 0):
        self.file_path = file_path
        self.device= device
        self.nmb_labels = nmb_labels
        self.lattice_size = lattice_size
        self.length = datasize

        #print('check',self.nmb_labels )

        #self.transform = transform

    def __len__(self):
        return self.length#batchize or full size? should be full size since dataloader goes through this ...right?

    def __transformation__(self, angle_lattice_array):
        #this transformations is only for the angle input
        angle_lattice_array = angle_lattice_array##.reshape(-1,self.lattice_size,self.lattice_size)
        x_lattice_array = np.cos(angle_lattice_array)
        y_lattice_array = np.sin(angle_lattice_array)

        vector_field = np.stack((x_lattice_array, y_lattice_array), axis=0)
        vector_field = rearrange(vector_field, 'c (h w) -> c h w', h=self.lattice_size, w=self.lattice_size)


        ##angle_lattice_tensor =  torch.from_numpy(angle_lattice_array_reshape).float().to(self.device)
        ##x_lattice_tensor = torch.cos(angle_lattice_tensor)
        ##y_lattice_tensor = torch.sin(angle_lattice_tensor)

        ##vectorfield = torch.cat([x_lattice_tensor,y_lattice_tensor],0)

        return vector_field

    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as h5f:
            input_spins_load = h5f['spins'][idx]#should have the form idx,latticesize*latticesize?
            input_defects_load = h5f['defects'][idx]
            #transformation part
            input_spins =  torch.from_numpy(self.__transformation__(angle_lattice_array=input_spins_load)).float().to(self.device)
            input_defects_load = rearrange(input_defects_load, '(h w) -> 1 h w', h=self.lattice_size, w=self.lattice_size)
            input_defects = torch.from_numpy(input_defects_load).float().to(self.device)
            if self.nmb_labels == 1:
                temperture_labels_load = h5f['temperatures'][idx]*0.
                temperture_labels =  torch.from_numpy(temperture_labels_load.reshape(1,1)).float().to(self.device).requires_grad_() # to have integer labeling

                return  {'Input':input_defects,'Label':temperture_labels},input_spins

            elif self.nmb_labels > 1:
                #print('check')
                temperture_labels_load = h5f['temperatures'][idx]
                
                if self.nmb_labels == 10:
                
                #when <= 0.3, 0.4-0.6, 0.7 ..
                ##check if label < 1 mak them in [0,9]!
                    temperture_labels =  torch.add(torch.from_numpy(temperture_labels_load.reshape(1,1)),1.).float().to(self.device).requires_grad_() # is now 1-9
                    #print(torch.unique(temperture_labels))
                
                elif self.nmb_labels == 9:
                    temperture_labels =  torch.from_numpy(temperture_labels_load.reshape(1,1)).float().to(self.device).requires_grad_() # is now 0-8

                return  {'Input':input_defects,'Label':temperture_labels},input_spins
            return input_defects, input_spins
        

#TODO: code duplication, if elif cases dont make a difference I think?
def create_dataset(trainings_data_path, data_config, device):

    if data_config['temperature_label_nmb'] > 0:
        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_{}_rotation_{}_later_rot_{}_latticesize_{}_defectnmb_{}_samplesize{}_temperature_{}.h5'.format(data_config["train_data_config"]['compare'],data_config["train_data_config"]['rotation'],data_config["train_data_config"]['later_rotation'],data_config["lattice_size"],data_config["train_data_config"]['defect_nmb'],data_config["datasize"],data_config['temperature']),device=device, lattice_size=data_config["lattice_Size"], datasize=data_config["datasize"], nmb_labels = data_config['nmb_label'])
    else:
        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_0_rotation_0_later_rot_1_latticesize_16_defectnmb_2_samplesize{}_temperature_{}.h5'.format(data_config["datasize"],data_config['temperature']),device=device, lattice_size=data_config["lattice_size"], datasize=data_config["datasize"], nmb_labels = data_config['nmb_label'])

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=data_config['batchsize'], shuffle=True)
    return dataloader