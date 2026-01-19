import pandas as pd
import numpy as np
import random

import torch
import torch.nn as nn
import torch.nn.functional as F



#Wasserstein-Loss

def dis_w_loss(D_real, D_gen):
    return torch.neg(torch.mean(D_real.view(-1), dim=0))+torch.mean(D_gen.view(-1),dim=0)

def gen_w_loss(D_gen):
    return torch.neg(torch.mean(D_gen.view(-1),dim=0))



##alternative_loss from WGAN-GP code
def dis_w_loss_alternative(D_real, D_gen):
    return torch.sub(torch.mean(D_real.view(-1), dim=0),torch.mean(D_gen.view(-1),dim=0))

def gen_w_loss_alternative(D_gen):
    return torch.mean(D_gen.view(-1),dim=0)


class XY_loss_function():
    def __init__(self, lattice_size, device):
        self.lattice_size = lattice_size
        self.two_pi = np.pi*2.0
        self.device = device
        self.plaquette_maker = nn.Unfold(kernel_size=(2,2),stride=1).to(self.device)
        self.plaq_index = torch.tensor([0,2,3,1,0]).to(self.device)

    def nn_diff(self, spin_lattices):

        spin_lattices.to(self.device)
        #print(spin_lattices.is_cuda)
        spin_lattices_halo = F.pad(spin_lattices,(1,1,1,1),"circular")
        nn_maker = nn.Unfold(kernel_size=(3,3),stride=1)

        nn_temp = nn_maker(spin_lattices_halo)

        nn_temp = nn_temp.view(spin_lattices.size(0),2,9,(self.lattice_size*self.lattice_size))

        next_neigh = torch.transpose(nn_temp,2,3)


        index = torch.tensor([1,3,4,5,7],device=self.device)#4 is the spin we are looking at? top, left , main,right, down

        all_nn = torch.index_select(next_neigh,dim=3,index=index)



        nene_diff = []

        for idx,nene in enumerate(all_nn):
            nn_cos =  nene[0]
            nn_cos_t = torch.transpose(nn_cos,0,1)

            nn_sin =  nene[1]
            nn_sin_t = torch.transpose(nn_sin,0,1)

            #this should now be the next neighbors of each spins

            nn_diff_per_lattice_x = [torch.abs(nn_cos_t[2]-nn_cos_t[3]),torch.abs(nn_cos_t[2]-nn_cos_t[4])]#should that be [2]-[0], [2]-[1]  ,4etc?

            nn_diff_per_lattice_y = [torch.abs(nn_sin_t[2]-nn_sin_t[3]),torch.abs(nn_sin_t[2]-nn_sin_t[4])]

            nn_diff_per_lattice_x_tensor = torch.stack(nn_diff_per_lattice_x, dim=0)#[4,L*L]



            nn_diff_per_lattice_y_tensor = torch.stack(nn_diff_per_lattice_y, dim=0)

            nn_diff_per_lattice_tensor_x = torch.transpose(nn_diff_per_lattice_x_tensor,0,1)

            nn_diff_per_lattice_tensor_x = nn_diff_per_lattice_tensor_x.view(1,self.lattice_size*self.lattice_size,-1)


            nn_diff_per_lattice_tensor_y = torch.transpose(nn_diff_per_lattice_y_tensor,0,1)

            nn_diff_per_lattice_tensor_y = nn_diff_per_lattice_tensor_y.view(1,self.lattice_size*self.lattice_size,-1)


            nn_diff_per_lattice_tensor = torch.cat((nn_diff_per_lattice_tensor_x,nn_diff_per_lattice_tensor_y),dim=0)

            nene_diff.append(nn_diff_per_lattice_tensor)

        nn_diff_tensor = torch.stack(nene_diff)#[batchsize,2,L*L,2]

        return nn_diff_tensor



###--------------testing------------------
    def set_original_magnetisation(self, dict_magnetisations):
        self.dict_origin_magent = dict_magnetisations

    def set_original_nn_angle_diff(self, dict_nn_angle_diff):
        self.dict_origin_nn_angle_diff = dict_nn_angle_diff

    def set_possible_labels(self, label_tensor=torch.tensor([0.0])):
        self.possible_labels = label_tensor


    def make_plaquettes(self, spins):
        generated_spins_temp_halo = F.pad(spins,(0,1,0,1),"circular")

        plaquettes_temp = self.plaquette_maker(generated_spins_temp_halo).view(spins.shape[0],2,4,self.lattice_size*self.lattice_size)

        plaquettes = torch.transpose(plaquettes_temp,2,3)

        index_full = self.plaq_index.repeat(spins.size(0),2,self.lattice_size*self.lattice_size,1)

        all_plaquettes = torch.gather(plaquettes, index=index_full, dim=-1)

        return all_plaquettes
    
    def vorticity_loss_cross_just_v_faster(self,generated_spins, defect_config, alpha_vortex = 1.0, loss_type = 'L2'):
        ##generated_spins should be in form (-1,2,lattice_size,lattice_size)

        ### first comes the vortex loss part 
        ## make plaquettes

        all_plaquettes = self.make_plaquettes(spins = generated_spins).to(self.device)

    #--------------------------------------------------------------------------
            #now only two dim with x and y is directly important
            #cross prduct of diffent spins and add them
            #z direction shows in which direction the spins change, originally zero
            #Crossproduct in plaquette counter clockwise starting with upper left corner



        fulldifference_alternative = torch.div(((torch.mul(all_plaquettes[:,0,:,0],all_plaquettes[:,1,:,1])-torch.mul(all_plaquettes[:,0,:,1],all_plaquettes[:,1,:,0])) 
        + (torch.mul(all_plaquettes[:,0,:,1],all_plaquettes[:,1,:,2])-torch.mul(all_plaquettes[:,0,:,2],all_plaquettes[:,1,:,1]))
        + (torch.mul(all_plaquettes[:,0,:,2],all_plaquettes[:,1,:,3])-torch.mul(all_plaquettes[:,0,:,3],all_plaquettes[:,1,:,2]))
        + (torch.mul(all_plaquettes[:,0,:,3],all_plaquettes[:,1,:,4])-torch.mul(all_plaquettes[:,0,:,4],all_plaquettes[:,1,:,3]))),4.0)
                                  



        generated_defects_alternative = fulldifference_alternative.view(-1,1,self.lattice_size,self.lattice_size)

        if loss_type == 'L1':

            diff_alternative = torch.abs(generated_defects_alternative.float() - defect_config.float())

        else:
            diff_alternative = torch.pow((generated_defects_alternative.float() - defect_config.float()),2)

        
        ## weighting the defect locations higher due to their sparcity
        weighted_diff_alternative = diff_alternative * (((torch.abs(defect_config)>0.5) + (torch.abs(diff_alternative.detach())>0.5))*(self.lattice_size*self.lattice_size)+1)

        extra_loss = alpha_vortex*torch.mean(weighted_diff_alternative)

        return  extra_loss
    
    def vorticity_loss_cross_full_faster(self,generated_spins, defect_config, loss_type = 'L2',magnet_marker= False, nn_marker= False, labels=None,alpha_vortex = 1.0, alpha_magnet=1.0, alpha_nn_diff = 1.0):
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


        


        ### if plaquertte spins change:
        ###not only the one spin where winding number is not zero should stay but also their plaquette one

        if nn_marker == True:
            temp_vector = self.possible_labels
            diff_fluct_nn_x_list = []
            diff_fluct_nn_y_list = []


            for temp_label in self.possible_labels:
                #tragnet_fluc_x = dict_real_fluct_x.get('{0}'.format(temp_label))
                #tragnet_fluc_y = dict_real_fluct_y.get('{0}'.format(temp_label))
                target_nn_angle_diff = self.dict_origin_nn_angle_diff.get('{0}'.format(temp_label))
                #print(target_nn_angle_diff.requires_grad)
                condition = torch.sum(labels==temp_label)
                #mean_per_temp_magnet_fluc_x =torch.where(labels==temp_label,magnet_fluc_x,tragnet_fluc_x)
                #mean_per_temp_magnet_fluc_y =torch.where(labels==temp_label,magnet_fluc_y,tragnet_fluc_y)
                temp_indexing_tensor = labels[:]==temp_label
                temperature_indices = temp_indexing_tensor.flatten().nonzero()

                #print(generated_spins.shape)
                #print(temp_indexing_tensor.shape)

                #print(generated_spins[temperature_indices].shape)

                if len(generated_spins[temperature_indices]) != 0:
                    generated_nn_per_temp = self.nn_diff(generated_spins[temperature_indices].view(-1,2,self.lattice_size,self.lattice_size))##, defect_config[temperature_indices]
                    diff_nn_x_loss = torch.mean(torch.pow((generated_nn_per_temp[:,0,:,:]-target_nn_angle_diff[0]),2))##should be weighted depending on defect distance
                    diff_nn_y_loss = torch.mean(torch.pow((generated_nn_per_temp[:,1,:,:]-target_nn_angle_diff[1]),2))
                    diff_fluct_nn_x_list.append(diff_nn_x_loss)
                    diff_fluct_nn_y_list.append(diff_nn_y_loss)


            fluct_nn_x_full = torch.mean(torch.stack(diff_fluct_nn_x_list,dim=0)).to(self.device)
            fluct_nn_y_full = torch.mean(torch.stack(diff_fluct_nn_y_list,dim=0)).to(self.device)

            extra_loss += alpha_nn_diff*(fluct_nn_x_full+fluct_nn_y_full)



        if magnet_marker == True:

            generated_magnet_list = []

            cos = generated_spins[:,0,:,:].view(-1,self.lattice_size*self.lattice_size)
            sin = generated_spins[:,1,:,:].view(-1,self.lattice_size*self.lattice_size)

            cosine_sum = torch.sum(cos,dim=1).view(-1,1)
            sinus_sum = torch.sum(sin,dim=1).view(-1,1)


            full_magnetisation_mean= []

            comparable_labels = 0.0



            for temp_label in self.possible_labels:
                    
                    
                    targnet_magnetisation = self.dict_origin_magent.get('{0}'.format(temp_label))
                    
                    condition = torch.sum(labels[:,:,0]==temp_label)
                    sub_condition = torch.sum(labels[:,:,0]!=temp_label)
                    alternative_cos_value = torch.sqrt(torch.div(torch.mul(torch.abs(targnet_magnetisation),np.power(self.lattice_size,4)),2))
                    sum_cos =torch.where(labels[:,:,0]==temp_label,cosine_sum,alternative_cos_value)
                    sum_sin =torch.where(labels[:,:,0]==temp_label,sinus_sum,alternative_cos_value)
                
                   
                    gen_magnetisations = torch.div((torch.add(torch.pow(sum_cos,2),torch.pow(sum_sin,2)).float()),(np.power(self.lattice_size,4)))

                  

                    if condition == 0:
                        normed_condition = 1.0
                    else:
                        normed_condition = condition.float()
                        comparable_labels += 1.0



                    diff_magnetisation = torch.div(torch.sum(torch.pow(torch.abs(targnet_magnetisation-gen_magnetisations),2)),normed_condition)

                

                    full_magnetisation_mean.append(diff_magnetisation)
                

            if int(len(full_magnetisation_mean)) == 1:

                full_gen_magnetisation = full_magnetisation_mean[0].to(self.device)

            else:
                full_gen_magnetisation = torch.div(torch.sum(torch.stack(full_magnetisation_mean,dim=0)),comparable_labels).to(self.device)
            extra_loss += alpha_magnet*full_gen_magnetisation

                
        return  extra_loss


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
