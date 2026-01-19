import torch
import torchvision.transforms as T

#muss ich nachher mal umschreiben wegen self kram



import pandas as pd
import numpy as np
from tqdm import tqdm



from wgan_loss_function import  XY_loss_function
from data_load import create_dataset, datapath_generation, load_models, create_models
from utils import fourier_input

import yaml

##import kornia

##[build-system]
###requires = ["setuptools", "wheel"]
###build-backend = "setuptools.build_meta"

##[project]
###name = "cWGAN_topological_defects"
###version = "0.1.0"
###description = "Training cWGAN for spin systems with topological defects"
###authors = [{name="Kyra H.M. Klos", email="kyra.klos@proton.me"},{name="Jan Disselhoff", email="kyra.klos@proton.me"}]
###readme = "README.md"
###license = {text = "Apache‑2.0"}
###dependencies = [
###    "numpy>=1.26",
###    "pandas>=2.0",
###    "torch>=1.4",
""
###    # …
##]

#kornia, einops, h5py, matplotlib


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')








 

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


    extra_loss = XY_loss_function(lattice_size=data_config['lattice_size'], device= device)

    #TODO: MAYBE TEST?????
    name_path = datapath_generation(model_path,full_configs)
    start_epoch = train_config['start_epoch']
    if start_epoch > 0: #load model
        generator, critic, critic_fourier = load_models(model_path, name_path,train_config, device)
    else: #create new model
        generator, critic, critic_fourier = create_models(generator_config, critic_config,train_config['gaussian_blur'], data_config['lattice_size'], train_config['extra_noise'])


    
    dataloader = create_dataset(trainings_data_path, data_config, device)
    
    
    if train_config['optimizer'] ==  'adam':
        generator_optimizer = torch.optim.Adam(generator.parameters(), betas = (train_config['optimizer_parameter'][0],train_config['optimizer_parameter'][1]),lr=train_config['LR_gen_start'])
        critic_optimizer = torch.optim.Adam(critic.parameters(), betas = (train_config['optimizer_parameter'][0],train_config['optimizer_parameter'][1]), lr=train_config['LR_critic_start'])
        if critic_fourier is not None:
            critic_fourier_optimizer= torch.optim.Adam(critic_fourier.parameters(), betas = (train_config['optimizer_parameter'][0],train_config['optimizer_parameter'][1]), lr=train_config['LR_critic_start'])
    
    
    generator.to(device)
    critic.to(device)
    if critic_fourier is not None:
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
        
        #Check if learning rate needs to be changed for critic
        if train_config['defect_loss_factor'][0] > 0. :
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

            
            # apply gaussian blur if wanted
            if train_config['gaussian_blur'][0] > 0. and train_config['gaussian_blur'][1] > 0.:
                input_tensor = gaussblur(input_tensor.view(-1,1,lattice_size,lattice_size))
                
            # input_tensor: batchsize x 1 x lattice x lattice
            # Describes the defect positions in the lattice 

            # output_tensor: batchsize x 2 x lattice x lattice
            # Describes the spin configurations in the lattice



            ##################################################################
            ################### TRAIN CRITIC  ################################
            ##################################################################
            generator.eval()
            critic.train()
            critic_optimizer.zero_grad()
            
            #generate a fake spin configuration
            fake_data = generator(input_tensor,labels=input_labels)
            
            #calculate gradient penalty between real and fake spin configurations with same defect positions
            gradient_penalty = critic.gradient_penalty(output_tensor, fake_data, input_tensor,labels=input_labels)

            # add noise to spin configurations if wanted to reduce overfitting of critic
            if critic_config['input_noise'] > 0.:

               output_tensor = output_tensor + (torch.randn(output_tensor.shape)/critic_config['input_noise']).to(output_tensor.device)
               output_tensor= torch.clip(output_tensor,-1.0,1.0)

               fake_data = fake_data + (torch.randn(fake_data.shape)/critic_config['input_noise']).to(fake_data.device)
               fake_data = torch.clip(fake_data,-1.0,1.0)




            #get critic outputs for real and fake spin configurations
            real_output = critic(output_tensor, input_tensor,labels=input_labels)
            fake_output = critic(fake_data, input_tensor,labels=input_labels)

            #calculate critic loss. Wasserstein loss + gradient penalty
            lossD = real_output.mean() - fake_output.mean()
            lossD = lossD + train_config['alpha_gradient_penalty']*gradient_penalty
            
            lossD.backward()
            lossDs.append(lossD.item())
            
            critic_optimizer.step()


            ##################################################################
            ################### TRAIN FOURIER CRITIC #########################
            ##################################################################
            if critic_fourier is not None:
                generator.eval()
                critic_fourier.train()
                critic_fourier_optimizer.zero_grad()
                
                # Generate new fake spin configuration
                fake_data = generator(input_tensor,labels=input_labels)
                

                # Prepare fourier tranformed spin configurations for critic input 
                fake_data_fourier = fourier_input(fake_data,log=critic_config['fourier_log'])
                output_tensor_fourier = fourier_input(output_tensor,log=critic_config['fourier_log'])

                # Calculate gradient penalty for fourier critic
                gradient_penalty_fourier = critic_fourier.gradient_penalty(output_tensor_fourier, fake_data_fourier, input_tensor,labels=input_labels)


                # Get fourier critic outputs for real and fake data
                real_output_fourier = critic_fourier(output_tensor_fourier, input_tensor,labels=input_labels)
                fake_output_fourier = critic_fourier(fake_data_fourier, input_tensor,labels=input_labels)

                # Calculate fourier critic loss. Wasserstein loss + gradient penalty
                lossD_fourier = real_output_fourier.mean() - fake_output_fourier.mean()
                lossD_fourier = lossD_fourier + train_config['alpha_gradient_penalty']*gradient_penalty_fourier
                
                lossD_fourier.backward()
                lossDs_fourier.append(lossD_fourier.item())

                critic_fourier_optimizer.step()
            else:
                continue

            ##################################################################
            ################### TRAIN GENERATOR ##############################
            ##################################################################
            if i%train_config['nmb_crit_gen'] == train_config['nmb_crit_gen'] - 1:
                # Only train generator every nmb_crit_gen steps
                critic.eval()
                critic_fourier.eval()
                generator.train()
                generator_optimizer.zero_grad()
                
                # Generate fake spin configuration
                fake_data = generator(input_tensor,labels=input_labels)

                # Get critic outputs for fake data
                fake_output = critic(fake_data, input_tensor,labels=input_labels)
                
                # Get fourier critic outputs for fake data
                if critic_fourier is not None:
                    fake_data_fourier = fourier_input(fake_data,log=critic_config['fourier_log'])
                    fake_output_fourier = critic_fourier(fake_data_fourier, input_tensor,labels=input_labels)
                else:
                    fake_output_fourier = torch.tensor(0.0, device=fake_data.device)


                # Calculate generator loss with different configurations, using critic outputs and vorticity loss if wanted
                if train_config['defect_loss_factor'][0] > 0. or train_config['defect_loss_factor'][1] > 0.:
                    if epoch >= train_config['change_epoch']:
                        if train_config['defect_loss_factor'][1] > 0.:
                            # contains addionally to vortex loss also mean alignment or magentisation loss (overall direction)
                            vortex_loss = extra_loss.vorticity_loss_cross_full_faster(loss_type = train_config['defect_loss_type'], generated_spins=fake_data, defect_config=input_tensor, alpha_vortex = train_config['defect_loss_factor'][0],alpha_magnet=train_config['defect_loss_factor'][1])
                            lossG = train_config['critic_factor']*(fake_output.mean() + fake_output_fourier.mean()) + vortex_loss
                        else:
                            # approximation of winding number calculation through cross product enforcing 
                            vortex_loss = extra_loss.vorticity_loss_cross_just_v_faster(loss_type = train_config['defect_loss_type'], generated_spins=fake_data, defect_config=input_tensor, alpha_vortex = 1.0)
                            lossG = train_config['critic_factor']*(fake_output.mean() + fake_output_fourier.mean()) + train_config['defect_loss_factor'][0]*vortex_loss
                    else:
                        lossG = train_config['critic_factor']*(fake_output.mean() + fake_output_fourier.mean())
                else:
                    lossG = train_config['critic_factor']*(fake_output.mean() + fake_output_fourier.mean())

                # Backward and save losses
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
                
                #Generator step
                generator_optimizer.step()

                epochs.append(epoch)
                output_critic_loss.append(lossD.item())

            # Progress printout
            if i%100==99:
                print("Epoch: ", epoch, "Batch: ", i, "Spin Loss C: ", np.mean(lossDs[-100:]), "Full Loss  G: ", 
                      "Fourier Loss C: ", np.mean(lossDs_fourier[-100:]), "Full Loss  G: ", 
                      np.mean(lossGs[-20:]).mean(),"Loss G Spin: ", np.mean(lossGs_spins[-20:]).mean(),
                      "Loss G Fourier: ", np.mean(lossGs_fourier[-20:]).mean()
                      ,np.mean(lossvortex[-20:]).mean())

        if with_stop:
            if epoch >= 20 and np.abs(np.mean(lossDs[-100:])) > 170.:
                break
            
        
        ##################################################################
        ################### SAVE RESULTS #################################
        ##################################################################
        if epoch%train_config['save_interval'] ==0:

            torch.save(generator,model_path + '/WGAN_checks'+ name_path +'Generator_check_{}.pth'.format(epoch))
            torch.save(critic,model_path + '/WGAN_checks'+ name_path +'Critic_check_{}.pth'.format(epoch))
            if critic_config['double_critic']:
                torch.save(critic_fourier,model_path + '/WGAN_checks'+ name_path +'Critic_fourier_check_{}.pth'.format(epoch))

            #Optionally
            if generation_output:

                fake_data = generator(input_tensor,labels=input_labels)

                generated_data_output = fake_data.detach().cpu()#.data()#[0]


                generated_data_output_x = generated_data_output[:,0,:,:]
                generated_data_output_y = generated_data_output[:,1,:,:]

                generated_data_output_x = generated_data_output_x.view(-1,1,data_config['lattice_size'],data_config['lattice_size'])
                generated_data_output_y = generated_data_output_y.view(-1,1,data_config['lattice_size'],data_config['lattice_size'])

                generated_data_output_x = generated_data_output_x.view(-1,data_config['lattice_size']*data_config['lattice_size'])
                generated_data_output_y = generated_data_output_y.view(-1,data_config['lattice_size']*data_config['lattice_size'])

                generated_data_output_x = torch.reshape(generated_data_output_x,(-1,))
                generated_data_output_y = torch.reshape(generated_data_output_y,(-1,))


                torch.save({
                    'epoch': epoch,
                    'generated_Data_x':generated_data_output_x,
                    'generated_Data_y':generated_data_output_y,
                    'Vortex_distribution': input_tensor.cpu(),
                }, model_path + '/Generated_Data_check/'+name_path+ '/Generated_Data{}.pt'.format(epoch))

    #save losses to csv
    full_loss = {'epochs':epochs, 'critic_loss':output_critic_loss, 'generator_loss':lossGs, 'defect_loss':lossvortex}

    df_full_loss = pd.DataFrame.from_dict(full_loss)
    df_full_loss.to_csv(model_path + '/WGAN_checks/'+ name_path + 'Full_loss.csv', index= False)


        



if __name__ == "__main__":
    with open('configuration.yaml', 'r') as file:
        configs = yaml.safe_load(file)
    model_path = configs['train_config']['model_path']
    
    train(model_path, configs)

