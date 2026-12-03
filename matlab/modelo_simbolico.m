%% Robot Símbolico
% Variables Símbolicos
syms L1 L2 L3 L4 L5 L6 Lg
syms q1 q2 q2 q3 q4 q5 q6

q  = [q1 q2 q3 q4 q5 q6];

H0_1 = Link([0, L1, 0, 0, 0, 0], 'modified');
H1_2 = Link([0, L2, 0, pi/2, 0, pi/2], 'modified');
H2_3 = Link([0, 0, L3, 0, 0, 0], 'modified');
H3_4 = Link([0, 0, L4, 0, 0, -pi/2], 'modified');
H4_5 = Link([0, L5, 0, -pi/2, 0, 0], 'modified');
H5_6 = Link([0, L6, 0, pi/2, 0, 0], 'modified');

H0_1.qlim = [-2*pi, 2*pi]; %+-360
H1_2.qlim = [-3*pi/4, 3*pi/4]; %+-135
H2_3.qlim = [-77*pi/90, 77*pi/90]; %+-154
H3_4.qlim = [-8*pi/9, 8*pi/9]; %+-160
H4_5.qlim = [-173*pi/180, 173*pi/180]; %+-173
H5_6.qlim = [-2*pi, 2*pi]; %+-360

% Combinando las articulaciones
R6 = SerialLink([H0_1 H1_2 H2_3 H3_4 H4_5 H5_6], 'name', 'E6sym')

R6.tool = transl(0, 0, Lg);
R6.tool

T_kine = R6.fkine(q).T;
T_kine = simplify(T_kine)
p_kine = T_kine(1:3,4)


% T = Rx(alpha)Dx(a)Rz(theta)Dz(d)
T01 = trotz(q1) * transl(0, 0, L1);
T12 = trotx(pi/2) * trotz(q2+pi/2) * transl(0, 0, L2);
T23 = transl(L3, 0, 0) * trotz(q3);
T34 = transl(L4, 0, 0) * trotz(q4-pi/2);
T45 = trotx(-pi/2) * trotz(q5) * transl(0, 0, L5);
T56 = trotx(pi/2) * trotz(q6) * transl(0, 0, L6);
T6E = transl(0, 0, Lg);

T = simplify(T01*T12*T23*T34*T45*T56*T6E)
p = T(1:3,4)


difference = simplify(T - T_kine)


J = simplify(jacobian(p, [L1, L2, L3, L4, L5, L6, Lg])); % error sensitivity
q_test = [0.3 -0.4 0.5 0.2 -0.7 0.9];
dL = ones(7,1);                          % assume 1 mm error in each
J_num = double(subs(J, q, q_test));
dp = J_num * dL                          % combined error, mm
worst = abs(J_num) * abs(dL)             % worst case per axis


