######################################
#import packages
import numpy as np
import math
import matplotlib.pyplot as plt
######################################
###Predefined Settings

##number iterations
numbIterations = 14000

##boundary conditions
p_total_in = 100000.0
T_total_in = 290.0
rho_total = 1.2

p_static_out = 82500.0

##solver settings
ft = 0.2
alpha = 0.2
t_delta = 0.00000625

##material properties
R_gas = 287.1
kappa = 1.4

##geometry
d = 0.01

######################################
###Initialisation

##import cell initialisation
inputFileName = 'CurrentCellBasedSolution.txt'
dataCell = np.loadtxt(inputFileName)

size_cell = np.size(dataCell, 0)
size_numbv = np.size(dataCell, 1)

print("size_cell")
print(size_cell)
print("size_numbv")
print(size_numbv)

areaCell = np.zeros(size_cell)
areaSW = np.zeros(size_cell)
densityCell = np.zeros(size_cell)
machNumberCell = np.zeros(size_cell)
p_staticCell = np.zeros(size_cell)
p_staticSW = np.zeros(size_cell)
T_staticCell = np.zeros(size_cell)
uVelCell = np.zeros(size_cell)
e_Cell = np.zeros(size_cell)
E_Cell = np.zeros(size_cell)

##cell volumes (cell area times cell length) for the uniform time step update
volCell = dataCell[:,0]*d

##create node field
size_node = size_cell + 1

areaNode = np.zeros(size_node)
densityNode = np.zeros(size_node)
machNumberNode = np.zeros(size_node)
p_staticNode = np.zeros(size_node)
T_staticNode = np.zeros(size_node)
uVelNode = np.zeros(size_node)
e_Node = np.zeros(size_node)
E_Node = np.zeros(size_node)

dataNode = np.zeros((size_node,size_numbv))

##create flux calculation field
massBalance = np.zeros(size_cell)
momentumBalance = np.zeros(size_cell)
energyBalance = np.zeros(size_cell)

##create conservative flow variables
rho = np.zeros(size_cell)
rho_next = np.zeros(size_cell)
rho_mid = np.zeros(size_cell)
rhoU = np.zeros(size_cell)
rhoU_next = np.zeros(size_cell)
rhoU_mid = np.zeros(size_cell)
rhoE = np.zeros(size_cell)
rhoE_next = np.zeros(size_cell)
rhoE_mid = np.zeros(size_cell)

##postprocessing

titles = ["rho", "rhoU", "rhoE", "Area", "U", "Ma", "p_stat", "T_stat", "rho_residual"]

# Konfiguration
rows, cols = 3, 3
save_every = 1
x = np.linspace(0, size_cell-1, size_cell)
postCell = np.zeros((rows*cols,size_cell))

fig, axs = plt.subplots(rows, cols, figsize=(16, 8))
fig.subplots_adjust(hspace=0.7)
plt.ion()  # Interaktiver Modus

# Plots initialisieren
lines = []
for idx, ax in enumerate(axs.flat):
    line, = ax.plot(x, postCell[idx])
    lines.append(line)
    #ax.set_xlim(0, size_cell)
    #ax.set_ylim(-1, 1)  # Anfangsbereich für y
    ax.set_title(titles[idx])


######################################
###Iterative Solving

for k in range(numbIterations):

    ##Read current cell solution
    for i in range(size_cell):
        areaCell[i] = dataCell[i][0]
        densityCell[i] = dataCell[i][1]
        machNumberCell[i] = dataCell[i][2]
        p_staticCell[i] = dataCell[i][3]*100
        T_staticCell[i] = dataCell[i][4]

        uVelCell[i] = (math.sqrt(kappa*R_gas*T_staticCell[i]))*machNumberCell[i]
        e_Cell[i] = p_staticCell[i]/(densityCell[i]*(kappa-1.0))
        E_Cell[i] = e_Cell[i] + 0.5*(uVelCell[i]*uVelCell[i])

        #print(uVelCell[i])

    ##Interpolate cell based solution to nodes
    #extrapolate on boundaries
    for i in range(size_numbv):   
        dataNode[0][i] = ((dataCell[0][i]-dataCell[1][i])/(d))*1.5*d + dataCell[1][i]
        dataNode[size_node-1][i] = ((dataCell[size_cell-1][i]-dataCell[size_cell-2][i])/(d))*1.5*d + dataCell[size_cell-2][i]
    

    #interpolate field to nodes
    for i in range(1,size_node-1):
        for j in range (size_numbv):
            dataNode[i][j] = (dataCell[i-1][j] + dataCell[i][j])/2.0

    #print(dataNode)

    for i in range(size_node):
        areaNode[i] = dataNode[i][0]
        densityNode[i] = dataNode[i][1]
        machNumberNode[i] = dataNode[i][2]
        p_staticNode[i] = dataNode[i][3] * 100
        T_staticNode[i] = dataNode[i][4]
    
        uVelNode[i] = (math.sqrt(kappa*R_gas*T_staticNode[i]))*machNumberNode[i]
        e_Node[i] = p_staticNode[i]/(densityNode[i]*(kappa-1.0))
        E_Node[i] = e_Node[i] + 0.5*(uVelNode[i]*uVelNode[i]) 

    #print(E_Node)

    ##Update boundary conditions
    #pressure outlet
    out = size_node-1
    p_staticNode[size_node-1] = p_static_out
    
    T_staticNode[out] = p_staticNode[out]/(densityNode[out]*R_gas)
    e_Node[out] = p_staticNode[out]/(densityNode[out]*(kappa-1.0))
    E_Node[out] = e_Node[out] + 0.5*uVelNode[out]*uVelNode[out]
    machNumberNode[out] = uVelNode[out]/math.sqrt(kappa*R_gas*T_staticNode[out])

    #stagnation inlet
    p_temp = p_staticNode[2] + ((p_staticNode[1]-p_staticNode[2])/d)*2*d
    p_temp = min(p_temp, p_total_in)
    
    T_staticNode[0] = T_total_in * ((p_temp/p_total_in)**((kappa-1)/kappa))

    densityNode[0] = p_temp/(R_gas*T_staticNode[0])

    p_staticNode[0]= p_temp

    Ma_temp = math.sqrt((2.0/(kappa-1))*((T_total_in/T_staticNode[0])-1))

    uVelNode[0] = Ma_temp*(math.sqrt(kappa*R_gas*T_staticNode[0]))
    
    machNumberNode[0] = Ma_temp
    e_Node[0] = p_staticNode[0]/(densityNode[0]*(kappa-1.0))
    E_Node[0] = e_Node[0] + 0.5*uVelNode[0]*uVelNode[0]

    #print(Ma_temp)
    #print(uVelNode[0])
    
    #assign values to side wall variables
    for i in range(size_cell):
        areaSW[i] = areaNode[i] - areaNode[i+1]
        p_staticSW[i] = (p_staticNode[i] + p_staticNode[i+1])/2

    ##Flux calculation
    for i in range(size_cell):
        massBalance[i] = -densityNode[i]*uVelNode[i]*areaNode[i] + densityNode[i+1]*uVelNode[i+1]*areaNode[i+1]
        #print(massBalance[i])
        momentumBalance[i] = (densityNode[i+1]*uVelNode[i+1]*areaNode[i+1]*uVelNode[i+1]) - (densityNode[i]*uVelNode[i]*areaNode[i]*uVelNode[i]) + p_staticSW[i]*areaSW[i] + p_staticNode[i+1]*areaNode[i+1] - p_staticNode[i]*areaNode[i]
        #print(momentumBalance[i])
        energyBalance[i] = densityNode[i+1]*E_Node[i+1]*uVelNode[i+1]*areaNode[i+1] - (densityNode[i]*E_Node[i]*uVelNode[i]*areaNode[i]) +  p_staticNode[i+1]*uVelNode[i+1]*areaNode[i+1] - p_staticNode[i]*uVelNode[i]*areaNode[i]
        #print(energyBalance)

    #print(uVelNode[0])
    #print(uVelNode[1])

    ##Update conservative flow variables
    
    for i in range(size_cell):
        rho[i] = densityCell[i]
        rhoU[i] = densityCell[i]*uVelCell[i]
        rhoE[i] = densityCell[i]*E_Cell[i]

    #print("rhoE[0]")
    #print(rhoE[0])
    rhoE_bound = (((R_gas*T_staticNode[0])/(kappa-1)) + 0.5*uVelNode[0]*uVelNode[0])*densityNode[0]
    rhoE_bound_out = (((R_gas*T_staticNode[size_node-1])/(kappa-1)) + 0.5*uVelNode[size_node-1]*uVelNode[size_node-1])*densityNode[size_node-1]

    #print("rhoE_bound")
    #print(rhoE_bound)

    rho_mid[0] = (rho[0] + densityNode[0])/2.0
    rhoU_mid[0] = (rhoU[0] + densityNode[0]*uVelNode[0])/2.0
    rhoE_mid[0] =  (rhoE[0] + rhoE_bound)/2.0

    for i in range(1,size_cell-1):
        rho_mid[i] = (rho[i-1] + rho[i+1])/2.0
        rhoU_mid[i] = (rhoU[i-1] + rhoU[i+1])/2.0
        rhoE_mid[i] = (rhoE[i-1] + rhoE[i+1])/2.0

    rho_mid[size_cell-1] = (rho[size_cell-1] + densityNode[size_node-1])/2.0
    rhoU_mid[size_cell-1] = (rhoU[size_cell-1] + densityNode[size_node-1]*uVelNode[size_node-1])/2.0
    rhoE_mid[size_cell-1] =  (rhoE[size_cell-1] + rhoE_bound_out )/2.0

    #print("rhoE_bound_out")
    #print(rhoE_bound_out)

    #print("rhoE[size_cell-1]")
    #print(rhoE[size_cell-1])

    #print(rhoE_mid)

    for i in range(size_cell):
        rho_next[i] = alpha*rho_mid[i] + (1-alpha)*rho[i] - (t_delta/volCell[i])*massBalance[i]
        rhoU_next[i] = alpha*rhoU_mid[i] + (1-alpha)*rhoU[i] - (t_delta/volCell[i])*momentumBalance[i]
        rhoE_next[i] = alpha*rhoE_mid[i] + (1-alpha)*rhoE[i] - (t_delta/volCell[i])*energyBalance[i]

    ##Update primitive flow variables
        
    for i in range(size_cell):
        densityCell[i] = rho_next[i]
        #print(rho_next[i])
        
        uVelCell[i] = rhoU_next[i]/rho_next[i]
        p_staticCell[i] = (rhoE_next[i] - 0.5*rho_next[i]*uVelCell[i]*uVelCell[i])*(kappa-1)
    
        T_staticCell[i] = p_staticCell[i]/(densityCell[i]*R_gas)
    
        machNumberCell[i] = uVelCell[i] / (math.sqrt(kappa*R_gas*T_staticCell[i]))

        dataCell[i][1] = densityCell[i]
        dataCell[i][2] = machNumberCell[i]
        dataCell[i][3] = p_staticCell[i]/100.0
        dataCell[i][4] = T_staticCell[i]

        postCell[0][i] = rho_next[i]
        postCell[1][i] = rhoU_next[i]
        postCell[2][i] = rhoE_next[i]
        postCell[3][i] = areaCell[i]
        postCell[4][i] = uVelCell[i]
        postCell[5][i] = machNumberCell[i]
        postCell[6][i] = p_staticCell[i]
        postCell[7][i] = T_staticCell[i]
        postCell[8][i] = massBalance[i]

    for j in range(rows * cols):
        lines[j].set_data(x, postCell[j])
        axs.flat[j].set_ylim(np.min(postCell[j]) - 0.1, np.max(postCell[j]) + 0.1)

    fig.suptitle(f"Iteration {k}", fontsize=16)
    plt.pause(0.1)

    if k % save_every == 0 and k > 0:
        fig.savefig(f"plot_iter_{k:03d}.png")

    print("End of Iteration")    
    print(k)
    print("----------------")
    #print(postCell[0])
    #print(x)
    #print(len(postCell[0]))


plt.ioff()
plt.show()
    











