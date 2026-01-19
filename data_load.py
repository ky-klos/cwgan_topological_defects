import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
from einops import rearrange
from utils import UnetGenerator, Critic,Critic_fourier
import os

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
        


def create_dataset(trainings_data_path, data_config, device):

    if data_config['temperature_label_nmb'] > 0:
        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_{}_rotation_{}_later_rot_{}_latticesize_{}_defectnmb_{}_samplesize{}_temperature_{}.h5'.format(data_config["train_data_config"]['compare'],data_config["train_data_config"]['rotation'],data_config["train_data_config"]['later_rotation'],data_config["lattice_size"],data_config["train_data_config"]['defect_nmb'],data_config["datasize"],data_config['temperature']),device=device, lattice_size=data_config["lattice_Size"], datasize=data_config["datasize"], nmb_labels = data_config['nmb_label'])
    else:
        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_0_rotation_0_later_rot_1_latticesize_16_defectnmb_2_samplesize{}_temperature_{}.h5'.format(data_config["datasize"],data_config['temperature']),device=device, lattice_size=data_config["lattice_size"], datasize=data_config["datasize"], nmb_labels = data_config['nmb_label'])

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=data_config['batchsize'], shuffle=True)
    return dataloader

def datapath_generation(model_path, configuration_attributes_dict):
    c_cfg = configuration_attributes_dict['critic_config']
    g_cfg = configuration_attributes_dict['generator_config']
    d_cfg = configuration_attributes_dict['data_config']
    t_cfg = configuration_attributes_dict['training_config']
    # Alias for readability (optional, but highly recommended)
    cfg = configuration_attributes_dict

    full_path_name = ""

    # 1. General & Optimizer
    full_path_name += f"/{d_cfg['temperature']}_temp_{d_cfg['temperature_label_nmb']}_labels_{t_cfg['optimizer']}_{t_cfg['optimizer_parameter']}"

    full_path_name += f"_change_epoch_{t_cfg['change_epoch']}_gp_factor_{t_cfg['alpha_gradient_penalty']}_nmb_crit_gen_{t_cfg['nmb_crit_gen']}"

    # 2. Generator Arch
    full_path_name += f"/gen_down_{g_cfg['downsampling']}_up_{g_cfg['upsampling']}_batchnorm_{g_cfg['batchnorm']}{g_cfg['activation_function']}_{g_cfg['activation_function_slope']}"

    # 3. Critic Arch
    full_path_name += f"/crit_norm_{c_cfg['norm']}_input_noise_{c_cfg['input_noise']}_dropout_{c_cfg['dropout']}{c_cfg['activation_function']}_{c_cfg['activation_function_slope']}"

    # 4. Learning Rates
    full_path_name += f"/gen_LR_start_{t_cfg['gen_LR_start']}_changed_{t_cfg['gen_LR_changed']}_crit_LR_start_{t_cfg['crit_LR_start']}_changed_{t_cfg['crit_LR_changed']}"

    # 5. Blur
    full_path_name += f"/gaussian_blur_{t_cfg['gaussian_blur']}"

    # 6. Depth & Defects
    full_path_name += f"/maxfeat_{g_cfg['max_feature_map']}_batchsize_{d_cfg['batchsize']}_depth_{g_cfg['add_depth']}_{t_cfg['defect_loss_type']}_{t_cfg['defect_loss_factor']}"

    # 7. Critic Depth
    full_path_name += f"/critic_4depth_maxfeat_{c_cfg['max_feature_map']}_depth_{c_cfg['add_depth']}"

    # 8. Regularization & Noise (Note the trailing slash / at the end)
    full_path_name += f"/gen_normlayer_{g_cfg['norm_layer']}_AdaInstart_{g_cfg['adaIn_start']}_gen_regul_{g_cfg['adaIn_regularizer']}_extranoise_{t_cfg['extra_noise']}_inception_5_avg_{g_cfg['conv_after_upsample']}_fourier_{c_cfg['fourier_log']}/"

    # 9. Conditionals
    if g_cfg['res']:
        full_path_name += "/res_gen_"

    if c_cfg['res']:
        full_path_name += "res_critic/"

    os.makedirs(model_path + 'WGAN_checks'+full_path_name, exist_ok=True) #+full_path_name
    os.makedirs(model_path + 'Generated_Data_check'+full_path_name, exist_ok=True) #+full_path_name

    return full_path_name

def create_models(generator_config, critic_config,gaussian_blur_params, lattice_size, extra_noise):
    
    if gaussian_blur_params[0] > 0. and gaussian_blur_params[1] > 0.:
        gaussian_blur = True

    generator = UnetGenerator(conv_after_upsample=generator_config['conv_after_upsample'],gaussian_blur_params=gaussian_blur,gaussian_blur=gaussian_blur,res = generator_config['res'],numb_temp_labels=generator_config['temperature_label_nmb'],
                                  activation_function = generator_config['activation_function'],activationfunction_parameter=generator_config['activation_function_slope'],
                                  calc_depth=generator_config['add_depth'],max_feature_map=generator_config['max_feature_map'],downsampling = generator_config['downsampling'],
                                  batchnorm=generator_config['batchnorm'], upsampling = generator_config['upsampling'],
                                  norm_layer = generator_config['norm_layer'], alpha = generator_config['adaIn_regularizer'], AdaIn_start =generator_config['adaIn_start'],
                                  extra_noise=extra_noise
        )
    critic = Critic(max_feat = critic_config['max_feature_map'],calc_depth=critic_config['add_depth'],use_droput=critic_config['dropout'],norm_layer=critic_config['norm'],numb_temp_labels=critic_config['temperature_label_nmb'], input_size=lattice_size,activation_function = critic_config['activation_function'],activationfunction_parameter=critic_config['activation_function_slope'],
                            res = critic_config['res'])
    
    
    if critic_config['double_critic'] and critic_config['identical_config']:
        critic_fourier = Critic(max_feat = critic_config['max_feature_map'],calc_depth=critic_config['add_depth'],use_droput=critic_config['dropout'],norm_layer=critic_config['norm'],numb_temp_labels=critic_config['temperature_label_nmb'], input_size=lattice_size,activation_function = critic_config['activation_function'],activationfunction_parameter=critic_config['activation_function_slope'],
                                res = critic_config['res'])
    
    elif critic_config['double_critic'] and not critic_config['identical_config']:
        critic_fourier = Critic_fourier(max_feat = critic_config['max_feature_map'],calc_depth=critic_config['add_depth'],use_droput=critic_config['dropout'],norm_layer=critic_config['norm'],numb_temp_labels=critic_config['temperature_label_nmb'], 
                                        input_size=lattice_size,activation_function = critic_config['activation_function'],activationfunction_parameter=critic_config['activation_function_slope'],
                                res = critic_config['res'],label_projection=critic_config['label_projection'],pre_decoding = critic_config['pre_decoding'],pos_norm=critic_config['pos_norm'],log_type=critic_config['log_type'],spectral_norm=critic_config['spectral_norm'],fouier_power_spectrum =critic_config['fouier_power_spectrum'],fourier_in_forward= critic_config['fourier_in_forward'])
                 #TODO batch include, include params in config file
    else:
        critic_fourier = None
    
    return generator, critic, critic_fourier


def load_models(model_path, name_path,train_config,critic_config,device):
    start_epoch = train_config['start_epoch']
    change_epoch = train_config['change_epoch']
    if start_epoch <=change_epoch:#same as change in LR
        ###load in saved models:
        generator = torch.load(model_path + name_path +'/Generator_check_{}.pth'.format(start_epoch)).to(device)
        critic = torch.load(model_path + name_path +'/Critic_check_{}.pth'.format(start_epoch)).to(device)
        if critic_config['double_critic']:
            critic_fourier = torch.load(model_path + name_path +'/Critic_fourier_check_{}.pth'.format(start_epoch)).to(device)
        else:
            critic_fourier = None


    elif start_epoch > change_epoch:
        generator = torch.load(model_path + name_path +'/Generator_check_{}.pth'.format(start_epoch)).to(device)
        critic = torch.load(model_path + name_path +'/Critic_check_{}.pth'.format(start_epoch)).to(device)
        if critic_config['double_critic']:
            critic_fourier = torch.load(model_path + name_path +'/Critic_fourier_check_{}.pth'.format(start_epoch)).to(device)
        else:
            critic_fourier = None

    return generator, critic, critic_fourier

