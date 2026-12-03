
% Distancias
L1 = 167;
L2 = 86;
L3 = 189;
L4 = 160;
L5 = 101;
L6 = 65;

% Pesos
m1 = 1;
m2 = 1;
m3 = 1;
m4 = 1;
m5 = 1;
m6 = 1;
mE = 1;

% Articulaciones de revolución
% Link[theta, d, a, alpha, sigma, offset], sigma=0 revolución, sigma=1
% prismatico
H0_1 = Link([0, L1, 0, 0, 0, 0], 'modified');
H0_1.qlim = [-2*pi, 2*pi]; %+-360
H0_1.m = m1;
H0_1.r = [0 0 0];
H0_1.I = zeros(3,3);
H0_1.Jm = 0;
H0_1.G = 1;

H1_2 = Link([0, L2, 0, pi/2, 0, pi/2], 'modified');
H1_2.qlim = [-3*pi/4, 3*pi/4]; %+-135
H1_2.m = m2;
H1_2.r = [0 0 0];
H1_2.I = zeros(3,3);
H1_2.Jm = 0;
H1_2.G = 1;

H2_3 = Link([0, 0, L3, 0, 0, 0], 'modified');
H2_3.qlim = [-77*pi/90, 77*pi/90]; %+-154
H2_3.m = m3;
H2_3.r = [0 0 0];
H2_3.I = zeros(3,3);
H2_3.Jm = 0;
H2_3.G = 1;

H3_4 = Link([0, 0, L4, 0, 0, -pi/2], 'modified');
H3_4.qlim = [-8*pi/9, 8*pi/9]; %+-160
H3_4.m = m4;
H3_4.r = [0 0 0];
H3_4.I = zeros(3,3);
H3_4.Jm = 0;
H3_4.G = 1;

H4_5 = Link([0, L5, 0, -pi/2, 0, 0], 'modified');
H4_5.qlim = [-173*pi/180, 173*pi/180]; %+-173
H4_5.m = m5;
H4_5.r = [0 0 0];
H4_5.I = zeros(3,3);
H4_5.Jm = 0;
H4_5.G = 1;

H5_6 = Link([0, L6, 0, pi/2, 0, 0], 'modified');
H5_6.qlim = [-2*pi, 2*pi]; %+-360
H5_6.m = m6;
H5_6.r = [0 0 0];
H5_6.I = zeros(3,3);
H5_6.Jm = 0;
H5_6.G = 1;

% Combinando las articulaciones
R6 = SerialLink([H0_1 H1_2 H2_3 H3_4 H4_5 H5_6], 'name', 'RRRRRR')

Lg = 70;                      % measured: flange face to end of suction cup (mm)
R6.tool = transl(0, 0, Lg);   % move Lg along z6, out from the flange
R6.tool

q0 = zeros(1,6);
T = R6.fkine(q0)              % pose of the gripper tip

R6.plot(q0, 'workspace', [-600 600 -600 600 0 800])
R6.teach(q0)

