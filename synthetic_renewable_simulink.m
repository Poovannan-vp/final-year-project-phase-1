%% Synthetic Renewable Energy Data Generation for Simulink LSTM Model
% This script creates realistic PV and Wind patterns for grid frequency control

clear; clc; close all;

%% Step 1: Generate Synthetic Renewable Energy Data
fprintf('Generating synthetic renewable energy data...\n');

% Simulation parameters
sim_duration = 1000;        % Total simulation time (seconds)
dt = 0.1;                  % Time step (seconds)
time_vec = 0:dt:sim_duration;
N = length(time_vec);

% Generate realistic PV pattern (solar irradiance based)
pv_base = generate_pv_pattern(time_vec);

% Generate realistic Wind pattern (wind speed based)
wind_base = generate_wind_pattern(time_vec);

% Add realistic variations and noise
pv_data = add_realistic_variations(pv_base, 'PV');
wind_data = add_realistic_variations(wind_base, 'Wind');

% Normalize to per-unit values [0, 1]
pv_pu = normalize_to_pu(pv_data);
wind_pu = normalize_to_pu(wind_data);

fprintf('Generated %d samples of synthetic renewable data\n', N);

%% Step 2: Create Simulink Data Sources
fprintf('Creating Simulink data sources...\n');

% Create timeseries objects for Simulink
pv_timeseries = timeseries(pv_pu, time_vec);
pv_timeseries.Name = 'PV Power';
pv_timeseries.DataInfo.Units = 'pu';

wind_timeseries = timeseries(wind_pu, time_vec);
wind_timeseries.Name = 'Wind Power';
wind_timeseries.DataInfo.Units = 'pu';

% Save to base workspace for Simulink
assignin('base', 'pv_timeseries', pv_timeseries);
assignin('base', 'wind_timeseries', wind_timeseries);
assignin('base', 'sim_time', sim_duration);
assignin('base', 'sample_time', dt);

%% Step 3: Train LSTM on Synthetic Data (if not already trained)
if ~exist('microgrid_lstm_net.mat', 'file')
    fprintf('Training LSTM on synthetic data...\n');
    train_lstm_on_synthetic_data(pv_pu, wind_pu);
else
    fprintf('Using existing trained LSTM model\n');
end

%% Step 4: Setup Grid System Parameters
setup_grid_parameters();

%% Step 5: Create Enhanced MATLAB Function for Simulink
create_enhanced_simulink_function();

%% Step 6: Create Simulink Model Programmatically
create_simulink_model();

%% Step 7: Visualization of Generated Data
visualize_synthetic_data(time_vec, pv_pu, wind_pu);

fprintf('\n=== Setup Complete ===\n');
fprintf('Synthetic renewable data ready for Simulink simulation!\n');
fprintf('Run the Simulink model: renewable_grid_control\n');

%% FUNCTIONS (must be at the end)

function pv_pattern = generate_pv_pattern(time_vec)
    % Generate realistic PV power pattern based on solar irradiance
    
    % Daily solar pattern (bell curve)
    day_length = 24 * 3600;  % 24 hours in seconds
    daily_pattern = zeros(size(time_vec));
    
    for i = 1:length(time_vec)
        t = time_vec(i);
        day_time = mod(t, day_length);
        hour_of_day = day_time / 3600;
        
        % Solar irradiance pattern (sunrise ~6AM, sunset ~6PM)
        if hour_of_day >= 6 && hour_of_day <= 18
            % Bell-shaped solar curve
            solar_angle = (hour_of_day - 12) * pi / 6;  % -?/2 to ?/2
            daily_pattern(i) = cos(solar_angle)^2;
        else
            daily_pattern(i) = 0;  % No solar power at night
        end
    end
    
    % Add seasonal variation (sinusoidal over days)
    year_length = 365 * 24 * 3600;
    seasonal_factor = 0.8 + 0.2 * cos(2 * pi * time_vec / year_length);
    
    pv_pattern = daily_pattern .* seasonal_factor;
end

function wind_pattern = generate_wind_pattern(time_vec)
    % Generate realistic wind power pattern
    
    % Base wind pattern with multiple harmonics
    f1 = 1/(6*3600);      % 6-hour cycle
    f2 = 1/(12*3600);     % 12-hour cycle  
    f3 = 1/(24*3600);     % 24-hour cycle
    
    wind_base = 0.4 + ...
                0.2 * sin(2*pi*f1*time_vec + pi/4) + ...
                0.15 * sin(2*pi*f2*time_vec + pi/2) + ...
                0.1 * sin(2*pi*f3*time_vec);
    
    % Add weather front effects (slower variations)
    weather_freq = 1/(3*24*3600);  % 3-day weather patterns
    weather_effect = 0.3 * sin(2*pi*weather_freq*time_vec + pi/6);
    
    wind_pattern = max(0, wind_base + weather_effect);
end

function data_varied = add_realistic_variations(base_data, type)
    % Add realistic variations including clouds, gusts, measurement noise
    
    N = length(base_data);
    data_varied = base_data;
    
    if strcmp(type, 'PV')
        % PV variations: cloud effects, inverter switching
        
        % Cloud shadows (random intermittent reductions)
        cloud_events = rand(N, 1) < 0.02;  % 2% chance per sample
        cloud_effect = -0.3 * cloud_events .* rand(N, 1);
        
        % High-frequency inverter noise
        hf_noise = 0.01 * randn(N, 1);
        
        data_varied = data_varied + cloud_effect + hf_noise;
        
    elseif strcmp(type, 'Wind')
        % Wind variations: gusts, turbulence
        
        % Wind gusts (sudden increases)
        gust_events = rand(N, 1) < 0.01;  % 1% chance per sample
        gust_effect = 0.4 * gust_events .* rand(N, 1);
        
        % Turbulence (correlated noise)
        turbulence = filter([1 -0.8], 1, 0.05 * randn(N, 1));
        
        data_varied = data_varied + gust_effect + turbulence;
    end
    
    % Ensure non-negative values
    data_varied = max(0, data_varied);
end

function data_pu = normalize_to_pu(data)
    % Normalize data to per-unit [0, 1] range
    data_min = min(data);
    data_max = max(data);
    
    if data_max > data_min
        data_pu = (data - data_min) / (data_max - data_min);
    else
        data_pu = data;
    end
    
    % Ensure values are in [0, 1]
    data_pu = max(0, min(1, data_pu));
end

function train_lstm_on_synthetic_data(pv_pu, wind_pu)
    % Train LSTM model on the synthetic data
    
    lookback = 30;
    numSamples = length(pv_pu) - lookback;
    
    % Create training sequences
    XTrain = cell(numSamples, 1);
    YTrain = zeros(numSamples, 2);
    
    fprintf('Preparing %d training sequences...\n', numSamples);
    for i = 1:numSamples
        XTrain{i} = [pv_pu(i:i+lookback-1)'; wind_pu(i:i+lookback-1)'];
        YTrain(i, :) = [pv_pu(i+lookback), wind_pu(i+lookback)];
    end
    
    % Use most data for training (no validation in 2018a)
    trainSize = floor(0.95 * numSamples);
    XTrainFinal = XTrain(1:trainSize);
    YTrainFinal = YTrain(1:trainSize, :);
    
    % Define LSTM network
    layers = [
        sequenceInputLayer(2)
        lstmLayer(50, 'OutputMode', 'last')
        fullyConnectedLayer(2)
        regressionLayer];
    
    options = trainingOptions('adam', ...
        'MaxEpochs', 20, ...
        'MiniBatchSize', 64, ...
        'InitialLearnRate', 0.01, ...
        'Verbose', true, ...
        'Plots', 'training-progress');
    
    % Train network
    fprintf('Training LSTM on synthetic data...\n');
    net = trainNetwork(XTrainFinal, YTrainFinal, layers, options);
    
    % Save model
    save('microgrid_lstm_net.mat', 'net', 'lookback');
    fprintf('LSTM model saved\n');
end

function setup_grid_parameters()
    % Setup grid system parameters for frequency control
    
    % Grid parameters
    H = 5;          % Inertia constant
    D = 1;          % Damping coefficient  
    R = 0.05;       % Droop
    T_g = 0.2;      % Governor time constant
    T_t = 0.5;      % Turbine time constant
    K_t = 1;        % Turbine gain
    
    % State-space matrices
    A_grid = [-D/(2*H),    1/(2*H),     0,       0;
               0,          -1/T_t,     K_t/T_t,  0;
               0,           0,         -1/T_g,   0;
               1,           0,          0,       0];
    
    B_grid = [1/(2*H),  -1/(2*H);
              0,         0;
              -1/(R*T_g), 0;
              0,         0];
    
    C_grid = [1, 0, 0, 0;
              0, 1, 0, 0];
    
    D_grid = zeros(2, 2);
    
    % PID parameters
    Kp = 20; Ki = 10; Kd = 0.5;
    
    % Save to workspace
    assignin('base', 'A_grid', A_grid);
    assignin('base', 'B_grid', B_grid);
    assignin('base', 'C_grid', C_grid);
    assignin('base', 'D_grid', D_grid);
    assignin('base', 'Kp', Kp);
    assignin('base', 'Ki', Ki);
    assignin('base', 'Kd', Kd);
    
    fprintf('Grid system parameters configured\n');
end

function create_enhanced_simulink_function()
    % Create enhanced MATLAB function for Simulink with synthetic data
    
    fid = fopen('lstm_grid_control_function.m', 'w');
    fprintf(fid, 'function [alpha_pv, alpha_wind, buffer_status] = lstm_grid_control_function(sim_time)\n');
    fprintf(fid, '%%%% Enhanced LSTM prediction function with synthetic data source\n\n');
    
    fprintf(fid, 'persistent pv_buffer wind_buffer buffer_idx buffer_full lstm_model lookback\n');
    fprintf(fid, 'persistent pv_ts wind_ts last_time\n\n');
    
    fprintf(fid, 'if isempty(pv_buffer)\n');
    fprintf(fid, '    %% Initialize on first call\n');
    fprintf(fid, '    lookback = 30;\n');
    fprintf(fid, '    pv_buffer = zeros(lookback, 1);\n');
    fprintf(fid, '    wind_buffer = zeros(lookback, 1);\n');
    fprintf(fid, '    buffer_idx = 1;\n');
    fprintf(fid, '    buffer_full = false;\n');
    fprintf(fid, '    last_time = 0;\n\n');
    
    fprintf(fid, '    %% Load LSTM model and data\n');
    fprintf(fid, '    model_data = load(''microgrid_lstm_net.mat'');\n');
    fprintf(fid, '    lstm_model = model_data.net;\n');
    fprintf(fid, '    \n');
    fprintf(fid, '    %% Load timeseries data\n');
    fprintf(fid, '    pv_ts = evalin(''base'', ''pv_timeseries'');\n');
    fprintf(fid, '    wind_ts = evalin(''base'', ''wind_timeseries'');\n');
    fprintf(fid, 'end\n\n');
    
    fprintf(fid, '%% Get current renewable power values from timeseries\n');
    fprintf(fid, 'pv_current = interp1(pv_ts.Time, pv_ts.Data, sim_time, ''linear'', ''extrap'');\n');
    fprintf(fid, 'wind_current = interp1(wind_ts.Time, wind_ts.Data, sim_time, ''linear'', ''extrap'');\n\n');
    
    fprintf(fid, '%% Update buffer only when time advances\n');
    fprintf(fid, 'if sim_time > last_time\n');
    fprintf(fid, '    pv_buffer(buffer_idx) = pv_current;\n');
    fprintf(fid, '    wind_buffer(buffer_idx) = wind_current;\n');
    fprintf(fid, '    buffer_idx = buffer_idx + 1;\n');
    fprintf(fid, '    last_time = sim_time;\n\n');
    
    fprintf(fid, '    if buffer_idx > lookback\n');
    fprintf(fid, '        buffer_idx = 1;\n');
    fprintf(fid, '        buffer_full = true;\n');
    fprintf(fid, '    end\n');
    fprintf(fid, 'end\n\n');
    
    fprintf(fid, 'if buffer_full\n');
    fprintf(fid, '    %% Reorder buffer chronologically\n');
    fprintf(fid, '    if buffer_idx == 1\n');
    fprintf(fid, '        pv_seq = pv_buffer;\n');
    fprintf(fid, '        wind_seq = wind_buffer;\n');
    fprintf(fid, '    else\n');
    fprintf(fid, '        pv_seq = [pv_buffer(buffer_idx:end); pv_buffer(1:buffer_idx-1)];\n');
    fprintf(fid, '        wind_seq = [wind_buffer(buffer_idx:end); wind_buffer(1:buffer_idx-1)];\n');
    fprintf(fid, '    end\n\n');
    
    fprintf(fid, '    %% LSTM prediction\n');
    fprintf(fid, '    try\n');
    fprintf(fid, '        X_input = [pv_seq''; wind_seq''];\n');
    fprintf(fid, '        prediction = predict(lstm_model, X_input);\n');
    fprintf(fid, '        alpha_pv = prediction(1);\n');
    fprintf(fid, '        alpha_wind = prediction(2);\n');
    fprintf(fid, '        buffer_status = 1;  %% Buffer full, LSTM active\n');
    fprintf(fid, '    catch\n');
    fprintf(fid, '        alpha_pv = pv_current;\n');
    fprintf(fid, '        alpha_wind = wind_current;\n');
    fprintf(fid, '        buffer_status = -1;  %% LSTM error\n');
    fprintf(fid, '    end\n');
    fprintf(fid, 'else\n');
    fprintf(fid, '    %% Buffer filling\n');
    fprintf(fid, '    alpha_pv = pv_current;\n');
    fprintf(fid, '    alpha_wind = wind_current;\n');
    fprintf(fid, '    buffer_status = 0;  %% Buffer filling\n');
    fprintf(fid, 'end\n\n');
    
    fprintf(fid, 'end\n');
    fclose(fid);
    
    fprintf('Enhanced Simulink function created: lstm_grid_control_function.m\n');
end

function create_simulink_model()
    % Create Simulink model programmatically
    
    model_name = 'renewable_grid_control';
    
    % Close model if already open
    try
        close_system(model_name, 0);
    catch
    end
    
    % Create new model
    new_system(model_name);
    open_system(model_name);
    
    fprintf('Created Simulink model: %s\n', model_name);
    fprintf('Add blocks and connections manually using the generated functions\n');
end

function visualize_synthetic_data(time_vec, pv_pu, wind_pu)
    % Visualize the generated synthetic renewable energy data
    
    figure('Position', [100, 100, 1200, 800]);
    
    % Plot first 24 hours for detail
    hours_to_show = 24;
    samples_per_hour = 3600 / (time_vec(2) - time_vec(1));
    end_idx = min(hours_to_show * samples_per_hour, length(time_vec));
    time_hours = time_vec(1:end_idx) / 3600;
    
    subplot(3,2,1);
    plot(time_hours, pv_pu(1:end_idx), 'b-', 'LineWidth', 1.5);
    title('PV Power (First 24 Hours)');
    xlabel('Time (hours)');
    ylabel('Power (pu)');
    grid on;
    
    subplot(3,2,2);
    plot(time_hours, wind_pu(1:end_idx), 'g-', 'LineWidth', 1.5);
    title('Wind Power (First 24 Hours)');
    xlabel('Time (hours)');
    ylabel('Power (pu)');
    grid on;
    
    % Full time series
    subplot(3,2,3);
    plot(time_vec/3600, pv_pu, 'b-', 'LineWidth', 1);
    title('PV Power (Full Series)');
    xlabel('Time (hours)');
    ylabel('Power (pu)');
    grid on;
    
    subplot(3,2,4);
    plot(time_vec/3600, wind_pu, 'g-', 'LineWidth', 1);
    title('Wind Power (Full Series)');
    xlabel('Time (hours)');
    ylabel('Power (pu)');
    grid on;
    
    % Combined plot
    subplot(3,2,5);
    plot(time_hours, pv_pu(1:end_idx), 'b-', 'LineWidth', 1.5);
    hold on;
    plot(time_hours, wind_pu(1:end_idx), 'g-', 'LineWidth', 1.5);
    title('Combined Renewable Power');
    xlabel('Time (hours)');
    ylabel('Power (pu)');
    legend('PV', 'Wind', 'Location', 'best');
    grid on;
    
    % Statistics
    subplot(3,2,6);
    histogram(pv_pu, 30, 'FaceAlpha', 0.7, 'FaceColor', 'blue');
    hold on;
    histogram(wind_pu, 30, 'FaceAlpha', 0.7, 'FaceColor', 'green');
    title('Power Distribution');
    xlabel('Power (pu)');
    ylabel('Frequency');
    legend('PV', 'Wind');
    grid on;
    
    % sgtitle not available in MATLAB 2018a - use text instead
    axes('Position', [0 0 1 1], 'Xlim', [0 1], 'Ylim', [0 1], 'Box', 'off', ...
         'Visible', 'off', 'Units', 'normalized', 'clipping', 'off');
    text(0.5, 0.98, 'Synthetic Renewable Energy Data for Grid Control', ...
         'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
         'FontSize', 14, 'FontWeight', 'bold');
end