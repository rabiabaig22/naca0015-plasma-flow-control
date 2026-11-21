import numpy as np, neuralfoil as nf
t=0.15
x=0.5*(1-np.cos(np.linspace(0,np.pi,101)))
yt=5*t*(0.2969*np.sqrt(x)-0.1260*x-0.3516*x**2+0.2843*x**3-0.1036*x**4)
c=np.vstack([np.column_stack([x[::-1],yt[::-1]]),np.column_stack([x[1:],-yt[1:]])])
al=np.array([0,2,4,6,8,10,12,14])
r9=nf.get_aero_from_coordinates(coordinates=c,alpha=al,Re=150000,n_crit=9,model_size="xlarge")
r4=nf.get_aero_from_coordinates(coordinates=c,alpha=al,Re=150000,n_crit=4.3,model_size="xlarge")
with open("results/neuralfoil_ref.csv","w") as f:
    f.write("alpha,CL_N9,CD_N9,CL_N4p3,CD_N4p3\n")
    for i,a in enumerate(al):
        f.write(f"{a},{r9['CL'][i]:.4f},{r9['CD'][i]:.5f},{r4['CL'][i]:.4f},{r4['CD'][i]:.5f}\n")
