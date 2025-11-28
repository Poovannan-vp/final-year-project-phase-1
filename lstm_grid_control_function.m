function [alpha_pv, alpha_wind, buffer_status] = lstm_grid_control_function(sim_time)
%% Enhanced LSTM prediction function with synthetic data source

persistent pv_buffer wind_buffer buffer_idx buffer_full lstm_model lookback
persistent pv_ts wind_ts last_time

if isempty(pv_buffer)
    % Initialize on first call
    lookback = 30;
    pv_buffer = zeros(lookback, 1);
    wind_buffer = zeros(lookback, 1);
    buffer_idx = 1;
    buffer_full = false;
    last_time = 0;

    % Load LSTM model and data
    model_data = load('microgrid_lstm_net.mat');
    lstm_model = model_data.net;
    
    % Load timeseries data
    pv_ts = evalin('base', 'pv_timeseries');
    wind_ts = evalin('base', 'wind_timeseries');
end

% Get current renewable power values from timeseries
pv_current = interp1(pv_ts.Time, pv_ts.Data, sim_time, 'linear', 'extrap');
wind_current = interp1(wind_ts.Time, wind_ts.Data, sim_time, 'linear', 'extrap');

% Update buffer only when time advances
if sim_time > last_time
    pv_buffer(buffer_idx) = pv_current;
    wind_buffer(buffer_idx) = wind_current;
    buffer_idx = buffer_idx + 1;
    last_time = sim_time;

    if buffer_idx > lookback
        buffer_idx = 1;
        buffer_full = true;
    end
end

if buffer_full
    % Reorder buffer chronologically
    if buffer_idx == 1
        pv_seq = pv_buffer;
        wind_seq = wind_buffer;
    else
        pv_seq = [pv_buffer(buffer_idx:end); pv_buffer(1:buffer_idx-1)];
        wind_seq = [wind_buffer(buffer_idx:end); wind_buffer(1:buffer_idx-1)];
    end

    % LSTM prediction
    try
        X_input = [pv_seq'; wind_seq'];
        prediction = predict(lstm_model, X_input);
        alpha_pv = prediction(1);
        alpha_wind = prediction(2);
        buffer_status = 1;  % Buffer full, LSTM active
    catch
        alpha_pv = pv_current;
        alpha_wind = wind_current;
        buffer_status = -1;  % LSTM error
    end
else
    % Buffer filling
    alpha_pv = pv_current;
    alpha_wind = wind_current;
    buffer_status = 0;  % Buffer filling
end

end
