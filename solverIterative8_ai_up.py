######################################
#import packages
import numpy as np
import math
import matplotlib.pyplot as plt
######################################
###Predefined Settings

##number iterations
numbIterations = 30000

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
save_every = 500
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
    areaCell = dataCell[:,0]
    densityCell = dataCell[:,1]
    machNumberCell = dataCell[:,2]
    p_staticCell = dataCell[:,3]*100
    T_staticCell = dataCell[:,4]

    uVelCell = np.sqrt(kappa*R_gas*T_staticCell)*machNumberCell
    e_Cell = p_staticCell/(densityCell*(kappa-1.0))
    E_Cell = e_Cell + 0.5*(uVelCell*uVelCell)

    ##Interpolate cell based solution to nodes
    #extrapolate on boundaries
    dataNode[0] = ((dataCell[0]-dataCell[1])/d)*1.5*d + dataCell[1]
    dataNode[-1] = ((dataCell[-1]-dataCell[-2])/d)*1.5*d + dataCell[-2]

    #interpolate field to nodes
    dataNode[1:-1] = (dataCell[:-1] + dataCell[1:])/2.0

    areaNode = dataNode[:,0]
    densityNode = dataNode[:,1]
    machNumberNode = dataNode[:,2]
    p_staticNode = dataNode[:,3]*100
    T_staticNode = dataNode[:,4]

    #np.sqrt does not stop at negative values (math.sqrt does), so check here
    if np.any(T_staticNode < 0):
        raise ValueError(f"Negative node temperature in iteration {k}")

    uVelNode = np.sqrt(kappa*R_gas*T_staticNode)*machNumberNode
    e_Node = p_staticNode/(densityNode*(kappa-1.0))
    E_Node = e_Node + 0.5*(uVelNode*uVelNode)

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
    areaSW = areaNode[:-1] - areaNode[1:]
    p_staticSW = (p_staticNode[:-1] + p_staticNode[1:])/2

    ##Flux calculation
    #fluxes at the nodes
    massFlux = densityNode*uVelNode*areaNode
    momentumFlux = massFlux*uVelNode
    energyFlux = densityNode*E_Node*uVelNode*areaNode
    pressureForce = p_staticNode*areaNode
    pressureWork = p_staticNode*uVelNode*areaNode

    #balance of each cell: right node [1:] minus left node [:-1]
    massBalance = massFlux[1:] - massFlux[:-1]
    momentumBalance = momentumFlux[1:] - momentumFlux[:-1] + p_staticSW*areaSW + pressureForce[1:] - pressureForce[:-1]
    energyBalance = energyFlux[1:] - energyFlux[:-1] + pressureWork[1:] - pressureWork[:-1]

    ##Update conservative flow variables
    rho = densityCell.copy()
    rhoU = densityCell*uVelCell
    rhoE = densityCell*E_Cell

    rhoE_bound = (((R_gas*T_staticNode[0])/(kappa-1)) + 0.5*uVelNode[0]*uVelNode[0])*densityNode[0]
    rhoE_bound_out = (((R_gas*T_staticNode[size_node-1])/(kappa-1)) + 0.5*uVelNode[size_node-1]*uVelNode[size_node-1])*densityNode[size_node-1]

    #boundary cells keep their own value
    rho_mid = rho.copy()
    rhoU_mid = rhoU.copy()
    rhoE_mid = rhoE.copy()

    #interior cells: average of left [:-2] and right [2:] neighbour
    rho_mid[1:-1] = (rho[:-2] + rho[2:])/2.0
    rhoU_mid[1:-1] = (rhoU[:-2] + rhoU[2:])/2.0
    rhoE_mid[1:-1] = (rhoE[:-2] + rhoE[2:])/2.0

    rho_next = alpha*rho_mid + (1-alpha)*rho - (t_delta/volCell)*massBalance
    rhoU_next = alpha*rhoU_mid + (1-alpha)*rhoU - (t_delta/volCell)*momentumBalance
    rhoE_next = alpha*rhoE_mid + (1-alpha)*rhoE - (t_delta/volCell)*energyBalance

    ##Update primitive flow variables
    densityCell = rho_next
    uVelCell = rhoU_next/rho_next
    p_staticCell = (rhoE_next - 0.5*rho_next*uVelCell*uVelCell)*(kappa-1)
    T_staticCell = p_staticCell/(densityCell*R_gas)

    if np.any(T_staticCell < 0):
        raise ValueError(f"Negative cell temperature in iteration {k}")

    machNumberCell = uVelCell/np.sqrt(kappa*R_gas*T_staticCell)

    dataCell[:,1] = densityCell
    dataCell[:,2] = machNumberCell
    dataCell[:,3] = p_staticCell/100.0
    dataCell[:,4] = T_staticCell

    postCell[0] = rho_next
    postCell[1] = rhoU_next
    postCell[2] = rhoE_next
    postCell[3] = areaCell
    postCell[4] = uVelCell
    postCell[5] = machNumberCell
    postCell[6] = p_staticCell
    postCell[7] = T_staticCell
    postCell[8] = massBalance

    if k % save_every == 0 or k == numbIterations-1:
        for j in range(rows * cols):
            lines[j].set_data(x, postCell[j])
            axs.flat[j].set_ylim(np.min(postCell[j]) - 0.1, np.max(postCell[j]) + 0.1)

        fig.suptitle(f"Iteration {k}", fontsize=16)
        plt.pause(0.001)
        fig.savefig(f"plot_iter_{k:05d}.png")

        print(f"End of Iteration {k}, max Mach {np.max(machNumberCell):.4f}")
    

plt.ioff()
plt.show()
    











