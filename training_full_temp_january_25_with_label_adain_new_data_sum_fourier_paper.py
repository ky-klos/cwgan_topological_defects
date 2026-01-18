from torch import nn
import torch
import torchvision.transforms as T

#muss ich nachher mal umschreiben wegen self kram



import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import matplotlib.pyplot as plt



from wgan_loss_function_jan_24 import  XY_loss_function
from data_load import create_dataset
from utils import UnetGenerator, Discrim

#plan here only main ?
#one utils for critic and gen
# data load in 
#head file
#config gen, config critic , config training
##import kornia


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



"""
def helper_plaquette(self):
    self.plaquette_maker = nn.Unfold(kernel_size=(2,2),stride=1).to(self.device)
    self.plaq_index = torch.tensor([0,2,3,1,0]).to(self.device)

def make_plaquettes(spins):
    ##helper_plaquette nees to be used beforehand
    generated_spins_temp_halo = F.pad(spins,(0,1,0,1),"circular")

    plaquettes_temp = self.plaquette_maker(generated_spins_temp_halo).view(spins.shape[0],2,4,self.lattice_size*self.lattice_size)

    plaquettes = torch.transpose(plaquettes_temp,2,3)

    index_full = self.plaq_index.repeat(spins.size(0),2,self.lattice_size*self.lattice_size,1)

    all_plaquettes = torch.gather(plaquettes, index=index_full, dim=-1)

    return all_plaquettes

def vorticity_loss_cross_full_faster(self,generated_spins, defect_config, magnet_marker= False, nn_marker= False, labels=None,alpha_vortex = 1.0, alpha_magnet=1.0, alpha_nn_diff = 1.0):
    ##generated_spins should be in form (-1,2,lattice_size,lattice_size)

    ### first comes the vortex loss part 
    ## make plaquettes

    all_plaquettes = self.make_plaquettes(spins = generated_spins).to(self.device)

#--------------------------------------------------------------------------
        #now only two dim with x and y is directly important
        #cross prduct of diffent spins and add them
        #z direction shosw in which direction the spins change
        #Z komponnente im original Null
        #Kreuzprodukt im Plaquette zwischen ersten und zweiten + kreuzprudkt z zwischen dritten und vierten



    fulldifference_alternative = torch.div(((torch.mul(all_plaquettes[:,0,:,0],all_plaquettes[:,1,:,1])-torch.mul(all_plaquettes[:,0,:,1],all_plaquettes[:,1,:,0])) 
    + (torch.mul(all_plaquettes[:,0,:,1],all_plaquettes[:,1,:,2])-torch.mul(all_plaquettes[:,0,:,2],all_plaquettes[:,1,:,1]))
    + (torch.mul(all_plaquettes[:,0,:,2],all_plaquettes[:,1,:,3])-torch.mul(all_plaquettes[:,0,:,3],all_plaquettes[:,1,:,2]))
    + (torch.mul(all_plaquettes[:,0,:,3],all_plaquettes[:,1,:,4])-torch.mul(all_plaquettes[:,0,:,4],all_plaquettes[:,1,:,3]))),4.0)
                                



    generated_defects_alternative = fulldifference_alternative.view(-1,1,self.lattice_size,self.lattice_size)


    diff_alternative = (torch.abs(generated_defects_alternative.float() - defect_config.float()))

    

    weighted_diff_alternative = diff_alternative * (((torch.abs(defect_config)>0.5) + (torch.abs(diff_alternative.detach())>0.5))*(self.lattice_size*self.lattice_size)+1)

    extra_loss = alpha_vortex*torch.mean(weighted_diff_alternative)

    """





        
    




#TODO: WTF JAN
extra_loss = XY_loss_function(lattice_size=16, device= device)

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
    discriminator = Discrim(max_feat = critic_config['max_feature_map'],calc_depth=critic_config['add_depth'],use_droput=critic_config['dropout'],norm_layer=critic_config['norm'],numb_temp_labels=critic_config['temperature_label_nmb'], input_size=lattice_size,activation_function = critic_config['activation_function'],activationfunction_parameter=critic_config['activation_function_slope'],
                            res = critic_config['res'])
    
    
    if critic_config['double_critic'] and critic_config['identical_config']:
        discriminator_fourier = Discrim(max_feat = critic_config['max_feature_map'],calc_depth=critic_config['add_depth'],use_droput=critic_config['dropout'],norm_layer=critic_config['norm'],numb_temp_labels=critic_config['temperature_label_nmb'], input_size=lattice_size,activation_function = critic_config['activation_function'],activationfunction_parameter=critic_config['activation_function_slope'],
                                res = critic_config['res'])
    else:
        discriminator_fourier = None #TODO: implement different critic here if wanted
    
    return generator, discriminator, discriminator_fourier


def load_models(model_path, name_path,train_config):
    start_epoch = train_config['start_epoch']
    change_epoch = train_config['change_epoch']
    if start_epoch <=change_epoch:#same as change in LR
        ###load in saved models:
        generator = torch.load(model_path + name_path +'/Generator_check_{}.pth'.format(start_epoch)).to(device)
        discriminator = torch.load(model_path + name_path +'/Critic_check_{}.pth'.format(start_epoch)).to(device)

        discriminator_fourier = torch.load(model_path + name_path +'/Critic_fourier_check_{}.pth'.format(start_epoch)).to(device)

    elif start_epoch > change_epoch:
        generator = torch.load(model_path + name_path +'/Generator_check_{}.pth'.format(start_epoch)).to(device)
        discriminator = torch.load(model_path + name_path +'/Critic_check_{}.pth'.format(start_epoch)).to(device)

        discriminator_fourier = torch.load(model_path + name_path +'/Critic_fourier_check_{}.pth'.format(start_epoch)).to(device)

    return generator, discriminator, discriminator_fourier



def wgan_setup_configuration(gaussian_blur,res, start_epoch, model_path, configuration_attributes_dict, lattice_size,new_training_data):

    name_path = datapath_generation(model_path=model_path,residual_block=res,configuration_attributes_dict=configuration_attributes_dict)
    if start_epoch == 0:
        generator = UnetGenerator(conv_after_upsample=configuration_attributes_dict['conv_after_upsample'],gaussian_blur_params=configuration_attributes_dict['gaussian_blur'],gaussian_blur=gaussian_blur,res = res,numb_temp_labels=configuration_attributes_dict['nmb_label'],
                                  activation_function = configuration_attributes_dict['activation_function'],activationfunction_parameter=configuration_attributes_dict['activation_function_slope'],
                                  calc_depth=configuration_attributes_dict['add_depth'],max_feature_map=configuration_attributes_dict['max_feature_map'],downsampling = configuration_attributes_dict['gen_downsampling'],
                                  batchnorm=configuration_attributes_dict['gen_batchnorm'], upsampling = configuration_attributes_dict['gen_upsampling'],
                                  norm_layer = configuration_attributes_dict['gen_norm_layer'], alpha = configuration_attributes_dict['gen_regularizer'], AdaIn_start =configuration_attributes_dict['AdaIn_start'],
                                  extra_noise=configuration_attributes_dict['extra_noise']
        )
        discriminator = Discrim(max_feat = configuration_attributes_dict['max_feature_map_critic'],calc_depth=configuration_attributes_dict['add_depth_critic'],use_droput=configuration_attributes_dict['crit_dropout'],norm_layer=configuration_attributes_dict['crit_norm'],numb_temp_labels=configuration_attributes_dict['nmb_label'], input_size=lattice_size,activation_function = configuration_attributes_dict['activation_function'],activationfunction_parameter=configuration_attributes_dict['activation_function_slope'],
                                res = configuration_attributes_dict['res_critic'])
        
        discriminator_fourier = Discrim(max_feat = configuration_attributes_dict['max_feature_map_critic'],calc_depth=configuration_attributes_dict['add_depth_critic'],use_droput=configuration_attributes_dict['crit_dropout'],norm_layer=configuration_attributes_dict['crit_norm'],numb_temp_labels=configuration_attributes_dict['nmb_label'], input_size=lattice_size,activation_function = configuration_attributes_dict['activation_function'],activationfunction_parameter=configuration_attributes_dict['activation_function_slope'],
                                res = configuration_attributes_dict['res_critic'])

    elif start_epoch <= configuration_attributes_dict['change_epoch']:#same as change in LR
        ###load in saved models:
        generator = torch.load(model_path + name_path +'/Generator_check_{}.pth'.format(start_epoch)).to(device)
        discriminator = torch.load(model_path + name_path +'/Critic_check_{}.pth'.format(start_epoch)).to(device)

    elif start_epoch > configuration_attributes_dict['change_epoch']:
        generator = torch.load(model_path + name_path +'/Generator_check_{}.pth'.format(start_epoch)).to(device)
        discriminator = torch.load(model_path + name_path +'/Critic_check_{}.pth'.format(start_epoch)).to(device)

    return name_path, generator, discriminator, discriminator_fourier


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
        full_path_name += "/residual_gen_"

    if c_cfg['res']:
        full_path_name += "res_critic/"

    os.makedirs(model_path + 'WGAN_checks'+full_path_name, exist_ok=True) #+full_path_name
    os.makedirs(model_path + 'Generated_Data_check'+full_path_name, exist_ok=True) #+full_path_name

    return full_path_name

def fourier_input(input_tensor,log=False):
    input_tensor = torch.fft.fft2(input_tensor)
    input_tensor = torch.fft.fftshift(input_tensor)
    input_tensor = torch.abs(input_tensor)**2
    if log == 'log_10':
        input_tensor = torch.log10(input_tensor +1.)
    elif log == 'log_e': #should make no difference but does?
        input_tensor = torch.log(input_tensor +1.)
    else:
        raise ValueError('No Log?')
    input_tensor = 2*(input_tensor/torch.max(input_tensor)-0.5)
    
    ##take log(1+x) of this 
    
    ##print(torch.max(input_tensor), torch.min(input_tensor))
    
    return input_tensor
 

def train(model_path,
          full_configs,
          with_stop=False,
          generation_output=False):

    generator_config = full_configs['generator_config']
    critic_config = full_configs['critic_config']
    data_config = full_configs['data_config']
    train_config = full_configs['training_config']
    
    lattice_size = data_config['lattice_size']
    trainings_data_path = data_config['trainings_data_path']
    num_epochs = train_config['num_epochs']
    if train_config['gaussian_blur'][0] > 0. and train_config['gaussian_blur'][1] > 0.:
        gaussblur = T.GaussianBlur(train_config['gaussian_blur'][0],train_config['gaussian_blur'][1])



    #TODO: MAYBE TEST?????
    name_path = datapath_generation(model_path,full_configs)
    start_epoch = train_config['start_epoch']
    if start_epoch > 0: #load model
        generator, critic, critic_fourier = load_models(model_path, name_path,train_config)
    else: #create new model
        generator, critic, critic_fourier = create_models(generator_config, critic_config,train_config['gaussian_blur'], data_config['lattice_size'], train_config['extra_noise'])


    #name_path, generator, critic, critic_fourier = wgan_setup_configuration(gaussian_blur=gaussian_blur,res=configuration_attributes_dict['res'],start_epoch=start_epoch, model_path=model_path, configuration_attributes_dict=configuration_attributes_dict, lattice_size=lattice_size,new_training_data=new_training_data)
    





    #create dataloader
    #full_training_data_gan_random_select_{}_classes.h5'.format(configuration_attributes_dict['nmb_label'])
    #'full_training_data_gan_random_select_changed_temp_{}.h5'
    #'full_training_data_gan_{}_corrected.h5'


    #TODO: replace with create_dataset(new_training_data, data_config)
    
    dataloader = create_dataset(trainings_data_path, data_config, device)
    
    #if new_training_data:
    #    if configuration_attributes_dict['temperature'] == 'full':
    #        #dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_temp_{}_full_label_{}.h5'.format(data_size,configuration_attributes_dict['nmb_label']),device=device, lattice_size=lattice_Size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #        ##dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_{}_rotation_{}_later_rot_{}_latticesize_{}_defectnmb_{}_samplesize{}_temperature_{}.h5'.format(train_data_config['compare'],train_data_config['rotation'],train_data_config['later_rotation'],lattice_size,train_data_config['defect_nmb'],data_size,0.1),device=device, lattice_size=lattice_Size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_{}_rotation_{}_later_rot_{}_latticesize_{}_defectnmb_{}_samplesize{}_temperature_{}.h5'.format(train_data_config['compare'],train_data_config['rotation'],train_data_config['later_rotation'],lattice_size,train_data_config['defect_nmb'],data_size,configuration_attributes_dict['temperature']),device=device, lattice_size=lattice_Size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #    elif configuration_attributes_dict['temperature'] == 'asymm_{}'.format([1,2]):
    #        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_{}_rotation_{}_later_rot_{}_latticesize_{}_defectnmb_{}_samplesize{}_temperature_{}.h5'.format(train_data_config['compare'],train_data_config['rotation'],train_data_config['later_rotation'],lattice_size,train_data_config['defect_nmb'],data_size,configuration_attributes_dict['temperature']),device=device, lattice_size=lattice_Size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #    elif configuration_attributes_dict['temperature'] == 'full_with_d4':
    #        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_{}_rotation_{}_later_rot_{}_latticesize_{}_defectnmb_{}_samplesize{}_temperature_{}.h5'.format(train_data_config['compare'],train_data_config['rotation'],train_data_config['later_rotation'],lattice_size,train_data_config['defect_nmb'],data_size,configuration_attributes_dict['temperature']),device=device, lattice_size=lattice_Size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #    elif configuration_attributes_dict['temperature'] == 'full_reduced_{}'.format(5):
    #        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_{}_rotation_{}_later_rot_{}_latticesize_{}_defectnmb_{}_samplesize{}_temperature_{}.h5'.format(train_data_config['compare'],train_data_config['rotation'],train_data_config['later_rotation'],lattice_size,train_data_config['defect_nmb'],data_size,configuration_attributes_dict['temperature']),device=device, lattice_size=lattice_Size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #    else:
    #        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_defect_distance_select_compare_0_rotation_0_later_rot_1_latticesize_16_defectnmb_2_samplesize{}_temperature_{}.h5'.format(data_size,configuration_attributes_dict['temperature']),device=device, lattice_size=lattice_size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #
    #else:
    #    if configuration_attributes_dict['temperature'] == 'full':
    #        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_random_select_{}_classes.h5'.format(configuration_attributes_dict['nmb_label']),device=device, lattice_size=lattice_size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #    else:
    #        dataset = ImageDataset_h5D(file_path=trainings_data_path+ 'full_training_data_gan_{}_corrected.h5'.format(configuration_attributes_dict['temperature']),device=device, lattice_size=lattice_size, datasize=data_size, nmb_labels = configuration_attributes_dict['nmb_label'])
    #
    #dataloader = torch.utils.data.DataLoader(dataset, batch_size=configuration_attributes_dict['batchsize'], shuffle=True)

    #create optimizers
    if train_config['optimizer'] ==  'adam':
        generator_optimizer = torch.optim.Adam(generator.parameters(), betas = (train_config['optimizer_parameter'][0],train_config['optimizer_parameter'][1]),lr=train_config['LR_gen_start'])
        critic_optimizer = torch.optim.Adam(critic.parameters(), betas = (train_config['optimizer_parameter'][0],train_config['optimizer_parameter'][1]), lr=train_config['LR_critic_start'])
        critic_fourier_optimizer= torch.optim.Adam(critic_fourier.parameters(), betas = (train_config['optimizer_parameter'][0],train_config['optimizer_parameter'][1]), lr=train_config['LR_critic_start'])
    
    
    generator.to(device)
    critic.to(device)
    critic_fourier.to(device)
    
    lossDs = []
    lossGs = []
    lossGs_spins = []
    lossGs_fourier = []
    lossDs_fourier = []
    output_critic_loss = []
    lossvortex = []
    epochs = []

    for epoch in range(start_epoch,num_epochs):

        print(epoch)
        ##removed change
        if train_config['defect_loss_factor'][0] > 0. :
            #print('check')
            if epoch >= train_config['change_epoch']:
                if train_config['LR_gen_changed'] != train_config['LR_gen_start']:
                    for g in generator_optimizer.param_groups:
                        g['lr'] = train_config['LR_gen_changed']


        for i, data in tqdm(enumerate(dataloader)):
            #get data

            if train_config['temperature_label_nmb'] > 0 :
                input_data, output_tensor = data
                input_labels = input_data['Label']
                input_tensor = input_data['Input']
                input_tensor = input_tensor.to(device)
                output_tensor = output_tensor.to(device)
                input_labels = input_labels.to(device).long()

            else:
                input_tensor, output_tensor = data
                input_tensor = input_tensor.to(device)
                output_tensor = output_tensor.to(device)
                input_labels = None

            #print(torch.unique(input_labels))

            if train_config['gaussian_blur'][0] > 0. and train_config['gaussian_blur'][1] > 0.:
                input_tensor = gaussblur(input_tensor.view(-1,1,lattice_size,lattice_size))
                
            generator.eval()
            critic.train()
            #train discriminator
            critic_optimizer.zero_grad()
            
            fake_data = generator(input_tensor,labels=input_labels)

            ## no spin norm 



            gradient_penalty = critic.gradient_penalty(output_tensor, fake_data, input_tensor,labels=input_labels)


            if critic_config['input_noise'] > 0.:

               output_tensor = output_tensor + (torch.randn(output_tensor.shape)/critic_config['input_noise']).to(output_tensor.device)

               output_tensor= torch.clip(output_tensor,-1.0,1.0)

               fake_data = fake_data + (torch.randn(fake_data.shape)/critic_config['input_noise']).to(fake_data.device)

               fake_data = torch.clip(fake_data,-1.0,1.0)





            real_output = critic(output_tensor, input_tensor,labels=input_labels)
            fake_output = critic(fake_data, input_tensor,labels=input_labels)




            
            lossD = real_output.mean() - fake_output.mean()


            lossD = lossD + train_config['alpha_gradient_penalty']*gradient_penalty
            lossD.backward()
            lossDs.append(lossD.item())


            critic_optimizer.step()
            
            generator.eval()
            critic_fourier.train()
            #train discriminator
            critic_fourier_optimizer.zero_grad()
            
            fake_data = generator(input_tensor,labels=input_labels)

            fake_data_fourier = fourier_input(fake_data,log=critic_config['fourier_log'])
            output_tensor_fourier = fourier_input(output_tensor,log=critic_config['fourier_log'])




            gradient_penalty_fourier = critic_fourier.gradient_penalty(output_tensor_fourier, fake_data_fourier, input_tensor,labels=input_labels)
            real_output_fourier = critic_fourier(output_tensor_fourier, input_tensor,labels=input_labels)
            fake_output_fourier = critic_fourier(fake_data_fourier, input_tensor,labels=input_labels)

            
            lossD_fourier = real_output_fourier.mean() - fake_output_fourier.mean()
            lossD_fourier = lossD_fourier + train_config['alpha_gradient_penalty']*gradient_penalty_fourier
            lossD_fourier.backward()
            lossDs_fourier.append(lossD_fourier.item())


            critic_fourier_optimizer.step()


            #train generator every nmb_crit_gen steps
            if i%train_config['nmb_crit_gen'] == train_config['nmb_crit_gen'] - 1:
                critic.eval()
                critic_fourier.eval()
                generator.train()
                generator_optimizer.zero_grad()
                

                fake_data = generator(input_tensor,labels=input_labels)


                fake_output = critic(fake_data, input_tensor,labels=input_labels)
                fake_data_fourier = fourier_input(fake_data,log=critic_config['fourier_log'])

                fake_output_fourier = critic_fourier(fake_data_fourier, input_tensor,labels=input_labels)


                if train_config['defect_loss_factor'][0] > 0. or train_config['defect_loss_factor'][1] > 0.:
                    if epoch >= train_config['change_epoch']:
                        #extra_factor = 1.+ (epoch-float(configuration_attributes_dict['change_epoch']))/float(configuration_attributes_dict['change_epoch'])


                        vortex_loss = extra_loss.vorticity_loss_cross_just_v_faster(loss_type = train_config['defect_loss_type'], generated_spins=fake_data, defect_config=input_tensor, alpha_vortex = 1.0)
                        lossG = 0.5*(fake_output.mean() + fake_output_fourier.mean()) + train_config['defect_loss_factor'][0]*vortex_loss

                    else:
                        lossG = 0.5*(fake_output.mean() + fake_output_fourier.mean())
                else:
                    lossG = 0.5*(fake_output.mean() + fake_output_fourier.mean())

                lossG.backward()
                lossGs.append(lossG.item())
                lossGs_spins.append(fake_output.mean().item())
                lossGs_fourier.append(fake_output_fourier.mean().item())
                
                if train_config['defect_loss_factor'][0] > 0. or train_config['defect_loss_factor'][1] > 0.:
                    if epoch >= train_config['change_epoch']:
                        lossvortex.append(vortex_loss.item())
                    else:
                        lossvortex.append(0.)
                else:
                    lossvortex.append(0.)
                
                generator_optimizer.step()

                epochs.append(epoch)
                output_critic_loss.append(lossD.item())


            if i%100==99:
                print("Epoch: ", epoch, "Batch: ", i, "Spin Loss C: ", np.mean(lossDs[-100:]), "Full Loss  G: ", 
                      "Fourier Loss C: ", np.mean(lossDs_fourier[-100:]), "Full Loss  G: ", 
                      np.mean(lossGs[-20:]).mean(),"Loss G Spin: ", np.mean(lossGs_spins[-20:]).mean(),
                      "Loss G Fourier: ", np.mean(lossGs_fourier[-20:]).mean()
                      ,np.mean(lossvortex[-20:]).mean())

        if with_stop:
            if epoch >= 20 and np.abs(np.mean(lossDs[-100:])) > 170.:
                break
            
        

        if epoch%10 ==0:

            torch.save(generator,model_path + '/WGAN_checks'+ name_path +'Generator_check_{}.pth'.format(epoch))

            torch.save(critic,model_path + '/WGAN_checks'+ name_path +'Critic_check_{}.pth'.format(epoch))

            torch.save(critic,model_path + '/WGAN_checks'+ name_path +'Critic_fourier_check_{}.pth'.format(epoch))

            #torch.save({'epoch':epoch, 'model_state_dict':generator.state_dict(), 'optimizer_state_dict':generator_optimizer.state_dict(),'loss':lossG.item()
            #            },model_path + '/WGAN_checks/'+ name_path +'/Generator_state_check_{}.pth'.format(epoch))

            #torch.save({'epoch':epoch, 'model_state_dict':critic.state_dict(), 'optimizer_state_dict':critic_optimizer.state_dict(),'loss':lossD.item()
            #            },model_path + '/WGAN_checks/'+ name_path +'/Critic_state_check_{}.pth'.format(epoch))

            if generation_output:

                fake_data = generator(input_tensor,labels=input_labels)

                generated_data_output = fake_data.detach().cpu()#.data()#[0]


                generated_data_output_x = generated_data_output[:,0,:,:]

                generated_data_output_y = generated_data_output[:,1,:,:]

                generated_data_output_x = generated_data_output_x.view(-1,1,16,16)

                generated_data_output_y = generated_data_output_y.view(-1,1,16,16)

                generated_data_output_x = generated_data_output_x.view(-1,16*16)#batchsize 16 remeber! for 32: 131 072

                generated_data_output_y = generated_data_output_y.view(-1,16*16)

                generated_data_output_x = torch.reshape(generated_data_output_x,(-1,))

                generated_data_output_y = torch.reshape(generated_data_output_y,(-1,))


                torch.save({
                    'epoch': epoch,
                    'generated_Data_x':generated_data_output_x,
                    'generated_Data_y':generated_data_output_y,
                    'Vortex_distribution': input_tensor.cpu(),
                }, model_path + '/Generated_Data_check/'+name_path+ '/Generated_Data{}.pt'.format(epoch))

    full_loss = {'epochs':epochs, 'critic_loss':output_critic_loss, 'generator_loss':lossGs, 'defect_loss':lossvortex}

    df_full_loss = pd.DataFrame.from_dict(full_loss)

    df_full_loss.to_csv(model_path + '/WGAN_checks/'+ name_path + 'Full_loss.csv', index= False)


        
            
    

 


def multible_training_iterations(fourier_log,conv_after_upsample,res_crit,train_data_config,res,model_path,trainings_data_path,loss_factors_list,extra_loss_type_list,added_depth_list,added_critic_depth,batchsize_list,activation_funct_list,activationfunction_attribute_list,nmb_critgen_list,lr_change_list,lr_start_list,criitc_input_noise,critdroput, gaussianblur, maxfeaturemap,maxfeaturemap_critic, temperature, nmb_labels, optimizer,optimizer_parameter, gradientpenalty_factor, change_epoch, gen_down_type, gen_up_type,criticnorm, batchnorm, datasize= 350000, epochs=82,lattice_size = 16,start_epoch=0, norm_layer = None, alpha = 0.5, AdaIn_start =0,extra_noise=False):
    attributes_dictionary = {'temperature': temperature ,# full , temp
                            'nmb_label': nmb_labels, # 0 or nmb labels
                            'optimizer': optimizer, #'adam'
                            'optimizer_parameter':optimizer_parameter, #(0.9,0.999)
                            'alpha_gradient_penalty': gradientpenalty_factor,#1.0
                            'change_epoch':change_epoch,#40
                            'max_feature_map':maxfeaturemap,#1,2,3
                            'gen_downsampling':gen_down_type,# max, avg, conv
                            'gen_upsampling':gen_up_type, # 'bilinear_interpol', 'conv_transposed'
                            'crit_norm':criticnorm, # 'instance'
                            'gen_batchnorm':batchnorm, #0,1
                            'input_noise':criitc_input_noise, #0. ,10. 
                            'crit_dropout': critdroput, # 0., 0.3
                            'gaussian_blur':gaussianblur, #(3,0.4) ?   
                            'gen_LR_start':1e-4,# 1e-3, 1e-4
                            'crit_LR_start':1e-4,# 1e-3, 1e-4
                            'gen_LR_changed':1e-4,# 1e-4, 1e-5
                            'crit_LR_changed':1e-4,# 1e-3, 1e-4
                            'nmb_crit_gen':5, # 5, 10, 20
                            'activation_function': 'leaky_Relu',# PRelu, Relu, leaky_Relu
                            'activation_function_slope': 0.01,# deps on type: PRelu: 0.25, Relu: 0. , leaky_Relu: 0.01, 
                            'batchsize':64,#32, 64, 128
                            'add_depth':0, # 0, 1,2
                            'defect_loss_type':'L1', # L1, L2
                            'defect_loss_factor':(0.,10.),# (0.,0.), (1.,0.), (10.,0.), ( 50.,0.)
                            'max_feature_map_critic':maxfeaturemap_critic,
                            'add_depth_critic': added_critic_depth,
                            'res' : res,
                            'gen_norm_layer':norm_layer,
                            'AdaIn_start':AdaIn_start,
                            'gen_regularizer':alpha,
                            'extra_noise':extra_noise,
                            'res_critic':res_crit,
                            'conv_after_upsample':conv_after_upsample,
                            'fourier_log':fourier_log,
                            }
    for lr_start in lr_start_list:
        attributes_dictionary['gen_LR_start'] = lr_start
        attributes_dictionary['crit_LR_start'] = lr_start
        attributes_dictionary['crit_LR_changed'] = lr_start
        for lr_change in lr_change_list: 
            attributes_dictionary['gen_LR_changed'] = lr_change
            for nmb_critgen in nmb_critgen_list:
                attributes_dictionary['nmb_crit_gen'] = nmb_critgen
                for activtation_funct in activation_funct_list:
                    attributes_dictionary['activation_function'] = activtation_funct
                    for activationfunction_attribute in activationfunction_attribute_list:
                        attributes_dictionary['activation_function_slope'] = activationfunction_attribute
                        for batchsize in batchsize_list:
                            attributes_dictionary['batchsize'] = batchsize
                            for added_depth in added_depth_list:
                                attributes_dictionary['add_depth'] = added_depth
                                for extra_loss_type in extra_loss_type_list:
                                    attributes_dictionary['defect_loss_type'] = extra_loss_type
                                    for (defects_loss,magnet_loss) in loss_factors_list:
                                        attributes_dictionary['defect_loss_factor'] = (defects_loss,magnet_loss)
                                        
                                        train(train_data_config=train_data_config,
                                              model_path=model_path,
                                              configuration_attributes_dict=attributes_dictionary,
                                              start_epoch=start_epoch,
                                              generation_output=False,
                                              trainings_data_path = trainings_data_path,
                                              num_epochs=epochs,
                                              data_size=datasize,
                                              lattice_size = lattice_size)
 
train_data_config ={'compare':int(False), 'rotation':int(False), 'later_rotation':int(True), 'defect_nmb':2}                                       
if __name__ == "__main__":
    
    change_epochs = ['sum']

    for n in [None]:#, 'instance']:#, 'adaIn']:
        
        for change in change_epochs:

            for a in ['3_5']:

 
                multible_training_iterations(fourier_log='log_10',conv_after_upsample=a,res_crit = True,train_data_config=train_data_config,res= False,model_path='./',trainings_data_path='./',loss_factors_list=[(100.,0.)],extra_loss_type_list=['L2'],added_depth_list=[0],added_critic_depth=0,batchsize_list=[64],activation_funct_list=['leaky_Relu'],activationfunction_attribute_list=[0.01],nmb_critgen_list=[10],lr_change_list=[1e-4],lr_start_list=[1e-4],criitc_input_noise=0.,critdroput=0., gaussianblur=(0.,0.), maxfeaturemap=4,maxfeaturemap_critic=4, temperature='full', nmb_labels=10, optimizer='adam',optimizer_parameter=(0.9,0.999), gradientpenalty_factor= 1.0, change_epoch= 40, gen_down_type=change, gen_up_type='conv_transposed',criticnorm=None, batchnorm=0, datasize= 315000, epochs=122,lattice_size = 16,start_epoch=0,norm_layer = n, alpha = 0.5, AdaIn_start =0,extra_noise=False)
