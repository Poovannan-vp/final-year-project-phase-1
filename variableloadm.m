t = (0:0.1:1000)';                      % Time vector (e.g., 0 to 1000 seconds, step 0.1s)
base = 1;                               % Base load value
variation = 0.2*sin(0.01*t) + 0.1*randn(size(t)); % Combined sinusoid and random noise
load_profile = base + variation;        % Final load profile
load_signal = [t, load_profile];        % For From Workspace block