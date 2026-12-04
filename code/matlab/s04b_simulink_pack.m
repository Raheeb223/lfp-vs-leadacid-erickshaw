function s04b_simulink_pack()
%S04B_SIMULINK_PACK  Pack-level 1RC Thevenin + lumped thermal model in Simulink, built from native blocks.
%   Builds rickshaw_pack_ecm.slx from code (no manual editing). The model is organised in subsystems that map
%   one-to-one onto the equations in the paper:
%     Load_Input        terminal power demand P(t): drive cycle, then constant-power charge
%     OCV               OCV(SOC): 1-D lookup table of the A123 C/20 mean curve, times 16 series cells
%     Current_Solver    I from P = I (Voc - v1 - I R0)   (I > 0 on discharge)
%     Thevenin_RC       dv1/dt = (R1 I - v1) / tau1
%     Terminal_Voltage  vt = Voc - v1 - R0 I
%     SOC_Counter       dSOC/dt = -I / (3600 Q_nom SOH)        (coulomb counting)
%     Thermal           mcp dT/dt = I^2 R0 + v1 I - hA (T - Tamb)
%     Ageing_Interface  SOH input (from the ageing loop) and Ah-throughput / FEC output (to the ageing loop)
%     Energy_Meters     energy out (discharge) and in (charge) at the terminals
%   Inputs: synthetic e-rickshaw power cycle (8 h), CALCE-identified parameters (results/ecm_fit.json),
%   OCV table (data/processed/a123_ocv25.csv). Compares with the Python implementation (packsim.py).
%
%   Run:  matlab -batch "cd code/matlab; s04b_simulink_pack"

here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(here));
ecm  = jsondecode(fileread(fullfile(root, 'results', 'ecm_fit.json')));
py   = jsondecode(fileread(fullfile(root, 'results', 'duty_cycle.json')));
ocvT = readtable(fullfile(root, 'data', 'processed', 'a123_ocv25.csv'));
cyc  = readtable(fullfile(root, 'data', 'processed', 'rickshaw_cycle_1h.csv'));

[socB, ia] = unique(ocvT.soc);
ocvB = ocvT.ocv(ia);
NS = 16; HOURS = 8; Tdrive = HOURS * 3600; Tamb = 28; soc0 = 1.0;
P = repmat(cyc.P_batt_W(:), HOURS, 1);
Pts = [(0:numel(P) - 1)', P];

mdl = 'rickshaw_pack_ecm';
build_model(mdl, here);
figdir = fullfile(root, 'paper', 'figs', 'simulink');
if ~exist(figdir, 'dir'), mkdir(figdir); end
export_diagrams(mdl, figdir);

% runs: six pack sizes at SOH = 1 (comparison with Python), plus the 5.12 kWh pack at SOH = 1 and 0.8
cases = [4 1; 5 1; 6 1; 8 1; 10 1; 12 1; 5.12 1; 5.12 0.8];
for k = size(cases, 1):-1:1
    E = cases(k, 1); soh = cases(k, 2);
    Q = E * 1000 / (NS * 3.2);
    in(k) = Simulink.SimulationInput(mdl);
    vars = struct('Pts', Pts, 'socB', socB, 'ocvB', ocvB, 'NS', NS, ...
        'R0', NS * ecm.R0Q_ohmAh / Q, 'R1', NS * ecm.R1Q_ohmAh / Q, 'tau', ecm.tau1_s, ...
        'Q', Q, 'SOH', soh, 'Tdrive', Tdrive, 'Pch', 0.2 * E * 1000, 'soc0', soc0, ...
        'mcp', 9.0 * E * 1000, 'hA', 0.5 * E, 'Tamb', Tamb, 'Tstop', Tdrive + 12 * 3600);
    fn = fieldnames(vars);
    for j = 1:numel(fn)
        in(k) = in(k).setVariable(fn{j}, vars.(fn{j}));
    end
end
out = sim(in, 'ShowProgress', 'off');

rows = struct([]); extra = struct([]);
for k = 1:size(cases, 1)
    o = out(k);
    if ~isempty(o.ErrorMessage), error(o.ErrorMessage); end
    t = o.tout; soc = o.get('soc_log'); vt = o.get('vt_log'); I = o.get('I_log');
    T = o.get('T_log'); Eout = o.get('Eout_log'); Ein = o.get('Ein_log'); fec = o.get('fec_log');
    E = cases(k, 1); soh = cases(k, 2); Q = E * 1000 / (NS * 3.2);
    drive = t <= Tdrive;
    r = struct();
    r.E_nom = E; r.SOH = soh;
    r.Eout_Wh = Eout(end) / 3600;
    r.Ein_Wh = Ein(end) / 3600;
    r.eta_rt = Eout(end) / Ein(end);
    r.dod = soc0 - min(soc);
    r.vmin_cell = min(vt(drive)) / NS;
    r.Imax_A = max(I);
    r.Cmax = max(I) / Q;
    r.t_charge_h = (t(end) - Tdrive) / 3600;
    r.dT_max = max(T) - Tamb;
    r.fec_day = fec(end);
    if k <= 6, rows = [rows, r]; else, extra = [extra, r]; end %#ok<AGROW>
    if (E == 5 && soh == 1) || (E == 5.12)
        tag = sprintf('%gkWh_soh%g', E, soh); tag = strrep(tag, '.', 'p');
        writetable(table(t, soc, vt, I, T, ...
            'VariableNames', {'t_s', 'soc', 'v_pack', 'I_A', 'T_C'}), ...
            fullfile(root, 'data', 'processed', ['simulink_trace_' tag '.csv']));
    end
end

% comparison with the Python implementation (same six sizes)
keys = {'eta_rt', 'dod', 'vmin_cell', 'Cmax', 't_charge_h', 'dT_max'};
cmp = struct();
for j = 1:numel(keys)
    a = [rows.(keys{j})]; b = [py.pack.(keys{j})];
    cmp.(keys{j}) = struct('max_abs_diff', max(abs(a - b)), 'max_rel_diff', max(abs(a - b) ./ abs(b)));
end
blocks = find_system(mdl, 'LookUnderMasks', 'all', 'FollowLinks', 'on', 'Type', 'Block');
res = struct('model', [mdl '.slx'], 'matlab_release', version('-release'), ...
    'solver', 'ode4, fixed step 1 s', 'n_blocks', numel(blocks), 'pack', rows, 'soh_cases', extra, ...
    'diff_vs_python', cmp);
fid = fopen(fullfile(root, 'results', 'simulink_pack.json'), 'w');
fwrite(fid, jsonencode(res, 'PrettyPrint', true)); fclose(fid);

fprintf('%6s %8s %8s %8s %8s %8s %8s\n', 'E', 'eta', 'DoD', 'Vmin', 'Cmax', 'tch_h', 'dT');
for k = 1:numel(rows)
    r = rows(k); p = py.pack(k);
    fprintf('SL %4g %8.4f %8.4f %8.4f %8.4f %8.3f %8.3f\n', r.E_nom, r.eta_rt, r.dod, r.vmin_cell, r.Cmax, r.t_charge_h, r.dT_max);
    fprintf('PY %4g %8.4f %8.4f %8.4f %8.4f %8.3f %8.3f\n', p.E_nom, p.eta_rt, p.dod, p.vmin_cell, p.Cmax, p.t_charge_h, p.dT_max);
end
for k = 1:numel(extra)
    r = extra(k);
    fprintf('SOH %4.2f E %5.2f: DoD %.4f Vmin %.4f dT %.3f FEC %.4f\n', r.SOH, r.E_nom, r.dod, r.vmin_cell, r.dT_max, r.fec_day);
end
disp(cmp)
end


% ===================================================================================== model construction
function build_model(mdl, outdir)
if bdIsLoaded(mdl), close_system(mdl, 0); end
f = fullfile(outdir, [mdl '.slx']);
if exist(f, 'file'), delete(f); end
new_system(mdl);
set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', 'ode4', 'FixedStep', '1', ...
    'StopTime', 'Tstop', 'ReturnWorkspaceOutputs', 'on', 'SaveTime', 'on', 'SaveOutput', 'off', ...
    'SignalLogging', 'off', 'SaveState', 'off');

% ---------------- top-level sources
add_block('simulink/Sources/Constant', [mdl '/Ambient_T'], 'Value', 'Tamb', 'Position', [40 520 110 550]);
add_block('simulink/Sources/Constant', [mdl '/SOH_from_ageing_loop'], 'Value', 'SOH', 'Position', [40 330 140 360]);

% ---------------- subsystems
S = @(name, pos) new_subsystem([mdl '/' name], pos);

% Load_Input: P = drive-cycle power while t < Tdrive, else -Pch (constant-power charge)
p = S('Load_Input', [40 60 170 120]);
add_block('simulink/Sources/From Workspace', [p '/Drive_cycle_P'], 'VariableName', 'Pts', ...
    'Interpolate', 'off', 'OutputAfterFinalValue', 'Setting to zero', 'SampleTime', '1', 'Position', [30 30 130 60]);
add_block('simulink/Sources/Clock', [p '/Clock'], 'Position', [30 100 60 130]);
add_block('simulink/Sources/Constant', [p '/T_drive'], 'Value', 'Tdrive', 'Position', [30 150 90 180]);
add_block('simulink/Logic and Bit Operations/Relational Operator', [p '/Driving'], 'Operator', '<', 'Position', [150 105 190 145]);
add_block('simulink/Sources/Constant', [p '/Charge_power'], 'Value', '-Pch', 'Position', [150 200 220 230]);
add_block('simulink/Signal Routing/Switch', [p '/Mode_switch'], 'Criteria', 'u2 ~= 0', 'Position', [280 30 330 230]);
add_block('simulink/Sinks/Out1', [p '/P_W'], 'Position', [390 120 420 140]);
lines(p, {'Drive_cycle_P/1', 'Mode_switch/1'; 'Clock/1', 'Driving/1'; 'T_drive/1', 'Driving/2'; ...
    'Driving/1', 'Mode_switch/2'; 'Charge_power/1', 'Mode_switch/3'; 'Mode_switch/1', 'P_W/1'});

% OCV: Voc = NS * OCV_cell(SOC)
p = S('OCV', [260 200 380 250]);
add_block('simulink/Sources/In1', [p '/SOC'], 'Position', [30 50 60 70]);
add_block('simulink/Lookup Tables/1-D Lookup Table', [p '/OCV_cell_lookup'], 'Table', 'ocvB', ...
    'BreakpointsForDimension1', 'socB', 'ExtrapMethod', 'Clip', 'Position', [110 35 180 85]);
add_block('simulink/Math Operations/Gain', [p '/x16_series'], 'Gain', 'NS', 'Position', [230 45 280 75]);
add_block('simulink/Sinks/Out1', [p '/Voc_V'], 'Position', [330 50 360 70]);
lines(p, {'SOC/1', 'OCV_cell_lookup/1'; 'OCV_cell_lookup/1', 'x16_series/1'; 'x16_series/1', 'Voc_V/1'});

% Current_Solver: MATLAB Function, I from P = I (Voc - v1 - I R0)
p = S('Current_Solver', [460 60 600 160]);
add_block('simulink/Sources/In1', [p '/P_W'], 'Position', [30 40 60 60]);
add_block('simulink/Sources/In1', [p '/Voc_V'], 'Position', [30 90 60 110]);
add_block('simulink/Sources/In1', [p '/v1_V'], 'Position', [30 140 60 160]);
add_block('simulink/User-Defined Functions/MATLAB Function', [p '/Solve_I'], 'Position', [120 30 260 170]);
ch = sfroot().find('-isa', 'Stateflow.EMChart', 'Path', [p '/Solve_I']);
ch.Script = strjoin({
    'function I = Solve_I(P, Voc, v1, R0)'
    '% Terminal power P (W, > 0 on discharge) = I * vt,  vt = Voc - v1 - R0*I.'
    '% Smaller root of R0*I^2 - (Voc - v1)*I + P = 0 (the physical branch).'
    'a = Voc - v1;'
    'I = (a - sqrt(max(a^2 - 4*R0*P, 0))) / (2*R0);'
    }, newline);
d = ch.find('-isa', 'Stateflow.Data', 'Name', 'R0'); d.Scope = 'Parameter';
add_block('simulink/Sinks/Out1', [p '/I_A'], 'Position', [320 90 350 110]);
lines(p, {'P_W/1', 'Solve_I/1'; 'Voc_V/1', 'Solve_I/2'; 'v1_V/1', 'Solve_I/3'; 'Solve_I/1', 'I_A/1'});

% Thevenin_RC: dv1/dt = (R1*I - v1)/tau
p = S('Thevenin_RC', [700 60 820 110]);
add_block('simulink/Sources/In1', [p '/I_A'], 'Position', [30 50 60 70]);
add_block('simulink/Math Operations/Gain', [p '/R1'], 'Gain', 'R1', 'Position', [100 45 150 75]);
add_block('simulink/Math Operations/Sum', [p '/Sum'], 'Inputs', '+-', 'Position', [190 45 210 75]);
add_block('simulink/Math Operations/Gain', [p '/inv_tau'], 'Gain', '1/tau', 'Position', [240 45 290 75]);
add_block('simulink/Continuous/Integrator', [p '/v1_state'], 'InitialCondition', '0', 'Position', [330 45 360 75]);
add_block('simulink/Sinks/Out1', [p '/v1_V'], 'Position', [420 50 450 70]);
lines(p, {'I_A/1', 'R1/1'; 'R1/1', 'Sum/1'; 'Sum/1', 'inv_tau/1'; 'inv_tau/1', 'v1_state/1'; ...
    'v1_state/1', 'v1_V/1'; 'v1_state/1', 'Sum/2'});

% Terminal_Voltage: vt = Voc - v1 - R0*I
p = S('Terminal_Voltage', [700 180 820 260]);
add_block('simulink/Sources/In1', [p '/Voc_V'], 'Position', [30 30 60 50]);
add_block('simulink/Sources/In1', [p '/v1_V'], 'Position', [30 80 60 100]);
add_block('simulink/Sources/In1', [p '/I_A'], 'Position', [30 130 60 150]);
add_block('simulink/Math Operations/Gain', [p '/R0'], 'Gain', 'R0', 'Position', [100 125 150 155]);
add_block('simulink/Math Operations/Sum', [p '/Sum'], 'Inputs', '+--', 'Position', [200 40 220 140]);
add_block('simulink/Sinks/Out1', [p '/vt_V'], 'Position', [280 80 310 100]);
lines(p, {'Voc_V/1', 'Sum/1'; 'v1_V/1', 'Sum/2'; 'I_A/1', 'R0/1'; 'R0/1', 'Sum/3'; 'Sum/1', 'vt_V/1'});

% SOC_Counter: dSOC/dt = -I / (3600 Q SOH)
p = S('SOC_Counter', [460 300 600 370]);
add_block('simulink/Sources/In1', [p '/I_A'], 'Position', [30 40 60 60]);
add_block('simulink/Sources/In1', [p '/SOH'], 'Position', [30 90 60 110]);
add_block('simulink/Math Operations/Gain', [p '/Q_nom_As'], 'Gain', '3600*Q', 'Position', [90 85 150 115]);
add_block('simulink/Math Operations/Divide', [p '/I_over_Qeff'], 'Position', [190 35 220 115]);
add_block('simulink/Math Operations/Gain', [p '/Discharge_neg'], 'Gain', '-1', 'Position', [250 60 290 90]);
add_block('simulink/Continuous/Integrator', [p '/SOC_state'], 'InitialCondition', 'soc0', 'Position', [330 60 360 90]);
add_block('simulink/Sinks/Out1', [p '/SOC'], 'Position', [410 65 440 85]);
lines(p, {'I_A/1', 'I_over_Qeff/1'; 'SOH/1', 'Q_nom_As/1'; 'Q_nom_As/1', 'I_over_Qeff/2'; ...
    'I_over_Qeff/1', 'Discharge_neg/1'; 'Discharge_neg/1', 'SOC_state/1'; 'SOC_state/1', 'SOC/1'});

% Thermal: mcp dT/dt = I^2 R0 + v1 I - hA (T - Tamb)
p = S('Thermal', [700 420 820 520]);
add_block('simulink/Sources/In1', [p '/I_A'], 'Position', [30 30 60 50]);
add_block('simulink/Sources/In1', [p '/v1_V'], 'Position', [30 110 60 130]);
add_block('simulink/Sources/In1', [p '/T_amb'], 'Position', [30 220 60 240]);
add_block('simulink/Math Operations/Product', [p '/I_sq'], 'Position', [100 20 130 60]);
add_block('simulink/Math Operations/Gain', [p '/R0'], 'Gain', 'R0', 'Position', [160 25 200 55]);
add_block('simulink/Math Operations/Product', [p '/v1_I'], 'Position', [100 95 130 135]);
add_block('simulink/Math Operations/Sum', [p '/Heat_W'], 'Inputs', '++', 'Position', [240 50 260 110]);
add_block('simulink/Math Operations/Sum', [p '/dT_amb'], 'Inputs', '+-', 'Position', [160 205 180 245]);
add_block('simulink/Math Operations/Gain', [p '/hA'], 'Gain', 'hA', 'Position', [210 210 250 240]);
add_block('simulink/Math Operations/Sum', [p '/Net_heat'], 'Inputs', '+-', 'Position', [300 70 320 230]);
add_block('simulink/Math Operations/Gain', [p '/inv_mcp'], 'Gain', '1/mcp', 'Position', [350 135 400 165]);
add_block('simulink/Continuous/Integrator', [p '/T_state'], 'InitialCondition', 'Tamb', 'Position', [430 135 460 165]);
add_block('simulink/Sinks/Out1', [p '/T_C'], 'Position', [510 140 540 160]);
add_block('simulink/Sinks/Out1', [p '/Loss_W'], 'Position', [510 30 540 50]);
lines(p, {'I_A/1', 'I_sq/1'; 'I_A/1', 'I_sq/2'; 'I_sq/1', 'R0/1'; 'R0/1', 'Heat_W/1'; ...
    'v1_V/1', 'v1_I/1'; 'I_A/1', 'v1_I/2'; 'v1_I/1', 'Heat_W/2'; 'Heat_W/1', 'Net_heat/1'; ...
    'T_state/1', 'dT_amb/1'; 'T_amb/1', 'dT_amb/2'; 'dT_amb/1', 'hA/1'; 'hA/1', 'Net_heat/2'; ...
    'Net_heat/1', 'inv_mcp/1'; 'inv_mcp/1', 'T_state/1'; 'T_state/1', 'T_C/1'; 'Heat_W/1', 'Loss_W/1'});

% Ageing_Interface: Ah throughput and full equivalent cycles for the ageing loop
p = S('Ageing_Interface', [460 440 600 500]);
add_block('simulink/Sources/In1', [p '/I_A'], 'Position', [30 40 60 60]);
add_block('simulink/Sources/In1', [p '/SOH'], 'Position', [30 110 60 130]);
add_block('simulink/Math Operations/Abs', [p '/Abs'], 'Position', [100 35 130 65]);
add_block('simulink/Continuous/Integrator', [p '/Throughput_As'], 'InitialCondition', '0', 'Position', [170 35 200 65]);
add_block('simulink/Math Operations/Gain', [p '/Q_nom_As_x2'], 'Gain', '2*3600*Q', 'Position', [100 105 160 135]);
add_block('simulink/Math Operations/Divide', [p '/FEC_calc'], 'Position', [240 40 270 130]);
add_block('simulink/Sinks/Out1', [p '/FEC'], 'Position', [320 75 350 95]);
lines(p, {'I_A/1', 'Abs/1'; 'Abs/1', 'Throughput_As/1'; 'Throughput_As/1', 'FEC_calc/1'; ...
    'SOH/1', 'Q_nom_As_x2/1'; 'Q_nom_As_x2/1', 'FEC_calc/2'; 'FEC_calc/1', 'FEC/1'});

% Energy_Meters: E_out = int max(vt I, 0) dt, E_in = int max(-vt I, 0) dt  (J)
p = S('Energy_Meters', [920 180 1040 260]);
add_block('simulink/Sources/In1', [p '/vt_V'], 'Position', [30 40 60 60]);
add_block('simulink/Sources/In1', [p '/I_A'], 'Position', [30 100 60 120]);
add_block('simulink/Math Operations/Product', [p '/P_term'], 'Position', [100 50 130 110]);
add_block('simulink/Discontinuities/Saturation', [p '/Discharge_part'], 'UpperLimit', 'inf', 'LowerLimit', '0', 'Position', [180 30 220 60]);
add_block('simulink/Math Operations/Gain', [p '/neg'], 'Gain', '-1', 'Position', [170 100 200 130]);
add_block('simulink/Discontinuities/Saturation', [p '/Charge_part'], 'UpperLimit', 'inf', 'LowerLimit', '0', 'Position', [230 100 270 130]);
add_block('simulink/Continuous/Integrator', [p '/E_out_J'], 'InitialCondition', '0', 'Position', [280 30 310 60]);
add_block('simulink/Continuous/Integrator', [p '/E_in_J'], 'InitialCondition', '0', 'Position', [320 100 350 130]);
add_block('simulink/Sinks/Out1', [p '/E_out'], 'Position', [380 35 410 55]);
add_block('simulink/Sinks/Out1', [p '/E_in'], 'Position', [400 105 430 125]);
lines(p, {'vt_V/1', 'P_term/1'; 'I_A/1', 'P_term/2'; 'P_term/1', 'Discharge_part/1'; 'P_term/1', 'neg/1'; ...
    'neg/1', 'Charge_part/1'; 'Discharge_part/1', 'E_out_J/1'; 'Charge_part/1', 'E_in_J/1'; ...
    'E_out_J/1', 'E_out/1'; 'E_in_J/1', 'E_in/1'});

% End_of_Charge: stop when t > Tdrive and SOC >= soc0
p = S('End_of_Charge', [920 330 1040 380]);
add_block('simulink/Sources/In1', [p '/SOC'], 'Position', [30 90 60 110]);
add_block('simulink/Sources/Clock', [p '/Clock'], 'Position', [30 30 60 60]);
add_block('simulink/Sources/Constant', [p '/T_drive'], 'Value', 'Tdrive', 'Position', [30 140 90 160]);
add_block('simulink/Sources/Constant', [p '/SOC_target'], 'Value', 'soc0', 'Position', [30 180 90 200]);
add_block('simulink/Logic and Bit Operations/Relational Operator', [p '/After_shift'], 'Operator', '>', 'Position', [130 30 170 70]);
add_block('simulink/Logic and Bit Operations/Relational Operator', [p '/Full'], 'Operator', '>=', 'Position', [130 95 170 135]);
add_block('simulink/Logic and Bit Operations/Logical Operator', [p '/AND'], 'Operator', 'AND', 'Position', [210 50 240 110]);
add_block('simulink/Sinks/Stop Simulation', [p '/Stop'], 'Position', [280 65 310 95]);
lines(p, {'Clock/1', 'After_shift/1'; 'T_drive/1', 'After_shift/2'; 'SOC/1', 'Full/1'; 'SOC_target/1', 'Full/2'; ...
    'After_shift/1', 'AND/1'; 'Full/1', 'AND/2'; 'AND/1', 'Stop/1'});

% ---------------- top-level wiring
top = {'Load_Input/1', 'Current_Solver/1'; 'OCV/1', 'Current_Solver/2'; 'Thevenin_RC/1', 'Current_Solver/3'; ...
    'Current_Solver/1', 'Thevenin_RC/1'; 'OCV/1', 'Terminal_Voltage/1'; 'Thevenin_RC/1', 'Terminal_Voltage/2'; ...
    'Current_Solver/1', 'Terminal_Voltage/3'; 'Current_Solver/1', 'SOC_Counter/1'; 'SOH_from_ageing_loop/1', 'SOC_Counter/2'; ...
    'SOC_Counter/1', 'OCV/1'; 'Current_Solver/1', 'Thermal/1'; 'Thevenin_RC/1', 'Thermal/2'; 'Ambient_T/1', 'Thermal/3'; ...
    'Current_Solver/1', 'Ageing_Interface/1'; 'SOH_from_ageing_loop/1', 'Ageing_Interface/2'; ...
    'Terminal_Voltage/1', 'Energy_Meters/1'; 'Current_Solver/1', 'Energy_Meters/2'; 'SOC_Counter/1', 'End_of_Charge/1'};
lines(mdl, top);

% ---------------- measurement points (To Workspace)
logs = {'soc_log', 'SOC_Counter/1', [1150 300]; 'T_log', 'Thermal/1', [1150 430]; 'vt_log', 'Terminal_Voltage/1', [1150 180]; ...
    'I_log', 'Current_Solver/1', [1150 60]; 'Eout_log', 'Energy_Meters/1', [1150 230]; 'Ein_log', 'Energy_Meters/2', [1150 260]; ...
    'fec_log', 'Ageing_Interface/1', [1150 480]; 'P_log', 'Load_Input/1', [1150 10]; 'loss_log', 'Thermal/2', [1150 520]};
for k = 1:size(logs, 1)
    xy = logs{k, 3};
    add_block('simulink/Sinks/To Workspace', [mdl '/' logs{k, 1}], 'VariableName', logs{k, 1}, ...
        'SaveFormat', 'Array', 'Position', [xy(1) xy(2) xy(1) + 80 xy(2) + 25]);
    add_line(mdl, logs{k, 2}, [logs{k, 1} '/1'], 'autorouting', 'on');
end
save_system(mdl, f);
end


function p = new_subsystem(p, pos)
add_block('simulink/Ports & Subsystems/Subsystem', p, 'Position', pos);
Simulink.SubSystem.deleteContents(p);
end


function lines(sys, L)
for k = 1:size(L, 1)
    add_line(sys, L{k, 1}, L{k, 2}, 'autorouting', 'on');
end
end


function export_diagrams(mdl, figdir)
% Export the top level and every subsystem as vector PDF and PNG (actual model diagrams, not drawings).
open_system(mdl);
subs = [{mdl}; find_system(mdl, 'SearchDepth', 1, 'BlockType', 'SubSystem')];
for k = 1:numel(subs)
    nm = strrep(subs{k}, [mdl '/'], '');
    if strcmp(nm, mdl), nm = 'top_level'; end
    try
        print(['-s' subs{k}], '-dpdf', fullfile(figdir, [nm '.pdf']));
        print(['-s' subs{k}], '-dpng', '-r200', fullfile(figdir, [nm '.png']));
    catch e
        warning('Diagram export failed for %s: %s', subs{k}, e.message);
    end
end
close_system(mdl, 0);
end
