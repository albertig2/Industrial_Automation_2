R6 = model();
% ---- Safety limits (PLACEHOLDERS: measure in the lab) ----
% hardware (user manual): J1 +-360, J2 +-135, J3 +-154, J4 +-160, J5 +-173, J6 +-360
qlim_safe = deg2rad([-350 350; -90 90; -150 150; -150 150; -150 150; -180 180]);
z_table  = 10;              % top of the mat in robot base frame (mm), approx.
margin_z = 20;              % clearance above table (mm)
r_min    = 100;             % keep-out radius of the wrist around the base axis (mm)
r_cup    = 210;             % keep-out radius of flange and cup: measured 200 mm on the robot + 10 margin
r_max    = 480;             % max tip distance from the shoulder (mm) 
z_max    = 350;             % highest tip position needed for the task (mm)

N = 20000;
rng(1);
reach = zeros(N,3);  safe = false(N,1);
for k = 1:N
    q = qlim_safe(:,1)' + rand(1,6) .* diff(qlim_safe,1,2)';
    T = eye(4);  P = zeros(7,3);
    for i = 1:6
        T = T * double(R6.links(i).A(q(i)));
        P(i,:) = T(1:3,4)';                 % frame origins
    end
    Tt = T * double(R6.tool);
    P(7,:) = Tt(1:3,4)';                    % gripper tip
    reach(k,:) = P(7,:);
    S = [P; (P(1:6,:) + P(2:7,:))/2];       % origins + midpoints
    above   = all(S(:,3) >= z_table + margin_z);
    clear_b = hypot(P(5,1), P(5,2)) >= r_min && all(hypot(P(6:7,1), P(6:7,2)) >= r_cup);
    in_reach = norm(P(7,:) - [0 0 R6.links(1).d]) <= r_max && P(7,3) <= z_max;
    safe(k) = above && clear_b && in_reach;
end
fprintf('safe: %d of %d\n', sum(safe), N);

titles = {'3D view', 'Top view (X-Y)', 'Side view (Y-Z)'};
views  = [35 25; 0 90; 90 0];
figure('Position', [100 100 1400 450]);
for v = 1:3
    subplot(1,3,v); hold on; grid on; axis equal
    plot3(reach(:,1), reach(:,2), reach(:,3), '.', 'Color', [.75 .75 .75], 'MarkerSize', 2);
    plot3(reach(safe,1), reach(safe,2), reach(safe,3), 'b.', 'MarkerSize', 2);
    view(views(v,:)); title(titles{v});
    xlabel('X (mm)'); ylabel('Y (mm)'); zlabel('Z (mm)');
end
legend('Reachable', 'Safe', 'Location', 'southoutside');