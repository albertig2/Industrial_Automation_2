R6 = model();
% ---- Safety limits (PLACEHOLDERS: measure in the lab) ----
qlim_safe = deg2rad([-180 180; -90 90; -140 140; -140 140; -150 150; -180 180]);
z_table  = 10;              % top of the mat in robot base frame (mm), approx.
margin_z = 20;              % clearance above table (mm)
r_min    = 100;             % keep-out radius around the base axis (mm)
r_max    = 480;             % max tip distance from the shoulder (mm) 
area_x   = [-250 150];      % task area on the table (mm)
area_y   = [ 180 450];
z_max    = 350;             % highest tip position needed for the task (mm)

N = 20000;
rng(1);
reach = zeros(N,3);  safe = false(N,1);  task = false(N,1);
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
    clear_b = all(hypot(P(5:7,1), P(5:7,2)) >= r_min);
    safe(k) = above && clear_b;
    p = P(7,:);
    task(k) = safe(k) && p(1) >= area_x(1) && p(1) <= area_x(2) && ...
              p(2) >= area_y(1) && p(2) <= area_y(2) && p(3) <= z_max;
end
fprintf('safe: %d, in task area: %d of %d\n', sum(safe), sum(task), N);

titles = {'3D view', 'Top view (X-Y)', 'Side view (Y-Z)'};
views  = [35 25; 0 90; 90 0];
figure('Position', [100 100 1400 450]);
for v = 1:3
    subplot(1,3,v); hold on; grid on; axis equal
    plot3(reach(:,1), reach(:,2), reach(:,3), '.', 'Color', [.75 .75 .75], 'MarkerSize', 2);
    plot3(reach(safe,1), reach(safe,2), reach(safe,3), 'b.', 'MarkerSize', 2);
    plot3(reach(task,1), reach(task,2), reach(task,3), 'g.', 'MarkerSize', 6);
    view(views(v,:)); title(titles{v});
    xlabel('X (mm)'); ylabel('Y (mm)'); zlabel('Z (mm)');
end
legend('Reachable', 'Safe', 'Task area', 'Location', 'southoutside');