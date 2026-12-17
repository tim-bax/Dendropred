import os
from brian2 import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter


# =============================================================================
# PARAMETERS
# =============================================================================

# --- network size ---
n_ensembles = 5           # ensembles in the main layer = pools in the top layer
n_per_ens   = 50          # main neurons per ensemble
n_per_pool  = 50          # top neurons per pool
N_main      = n_ensembles * n_per_ens
N_top       = n_ensembles * n_per_pool

# --- soma, the same in both layers: leaky integrate-and-fire + adaptation ---
tau_m       = 15*ms       # membrane time constant
v_rest      = -70*mV
v_reset     = -65*mV
v_threshold = -50*mV
t_ref       = 5*ms        # refractory period
sigma       = 3*mV        # SD of the membrane noise (inputs not modelled explicitly)
tau_syn     = 3*ms        # decay of the fast (AMPA) synaptic current
tau_adapt   = 100*ms      # decay of the adaptation current
b_adapt     = 2*mV        # adaptation added by each spike

# --- apical dendrite of the main neurons (the Ca2+ spike zone) ---
tau_d          = 10*ms    # dendritic membrane time constant
g_to_soma      = 0.5      # dendrite -> soma coupling, relative to the soma's leak
g_to_dend      = 0.1      # soma -> dendrite coupling, relative to the dendrite's leak
bAP            = 10*mV    # depolarisation of the dendrite by each back-propagating spike
v_ca_threshold = -50*mV   # a dendrite above this starts a Ca2+ spike. One bAP plus one full volley
                          # reach it when the bAP comes ~4.5-8.5 ms after the volley arrives; either
                          # alone stays ~9 mV below; two bAPs 5 ms apart, or two volleys 10 ms
                          # apart, ~3-4 mV below
ca_drive       = 80*mV    # Ca2+ current during a Ca2+ spike: drives the dendrite to about 0 mV
T_ca           = 25*ms    # duration of a Ca2+ spike
t_ca_ref       = 100*ms   # no new Ca2+ spike for this long after one ends (Ca2+ channels inactivate)

# --- connections. Weights are the peak of the PSP in the target compartment ---
p_within    = 0.4         # main -> main, same ensemble
p_between   = 0.03        # main -> main, different ensembles
w_lat       = 0.4*mV      # main -> main, on the soma
p_up        = 0.5         # main ensemble k -> top pool k
w_up        = 1.5*mV
w_top_lat   = 2*mV        # top -> top inside a pool, all-to-all: makes the pool fire as one volley
w_td        = 0.2*mV      # top pool k -> dendrites of ensemble k, all-to-all.
                          # A full volley of 50 spikes: about 10 mV in the dendrite

# --- delays ---
delay_local = 1*ms        # inside a layer
delay_loop  = 5*ms        # main -> top, and top -> main dendrite

# --- inputs to the main layer: many weak, independent Poisson inputs per neuron ---
# (rates are higher than in ensemble_model.py because the dendrite makes the soma leakier)
n_bg        = 500         # background inputs: every main neuron, always on
rate_bg     = 2.6*Hz
w_bg        = 0.5*mV
n_stim      = 100         # stimulus inputs: only stimulated neurons, only during the stimulus
rate_stim   = 6*Hz
w_stim      = 0.5*mV

# --- protocol ---
t_pre       = 300*ms      # before the stimulus
t_stim      = 1000*ms     # stimulus on
t_post      = 400*ms      # after the stimulus
n_trials    = 20          # trials per condition; trial k uses the seed rng_seed + k
rng_seed    = 1           # seed of the first trial, which the rasters and time courses show

# --- readout ---
t_skip      = 50*ms       # left out at the start of each epoch (simulation start, stimulus on, off)
tau_A       = 5*ms        # smoothing of the spike trains for R_sync
T_window    = 50*ms       # window for the fine-scale R_sync (table and time course)
min_active  = 2           # R_sync needs at least this many neurons firing in the window
burst_isi   = 12*ms       # spikes closer than this belong to the same burst


# =============================================================================
# NETWORK
# =============================================================================

def psp_to_jump(peak, tau_mem):
    """Synaptic current jump that gives a PSP with this peak in a compartment with
    membrane time constant tau_mem (ignoring the coupling between compartments)."""
    t_peak = tau_mem*tau_syn/(tau_mem - tau_syn) * log(tau_mem/tau_syn)
    shape  = tau_syn/(tau_mem - tau_syn) * (exp(-t_peak/tau_mem) - exp(-t_peak/tau_syn))
    return peak / shape


def simulate(stim_neurons, top_down=True, trial_seed=rng_seed):
    """Build the network, run the protocol, and return spikes and Ca2+ spikes (times in ms)."""
    start_scope()
    seed(trial_seed)

    # current jumps that give the PSP peaks set above
    J_lat, J_up, J_top_lat = psp_to_jump(w_lat, tau_m), psp_to_jump(w_up, tau_m), psp_to_jump(w_top_lat, tau_m)
    J_bg, J_stim           = psp_to_jump(w_bg, tau_m), psp_to_jump(w_stim, tau_m)
    J_td                   = psp_to_jump(w_td, tau_d)

    # --- neurons ---
    main_eqs = '''
    # soma
    dv/dt = (v_rest - v + I_syn - a + g_to_soma*(v_d - v)) / tau_m + sigma*sqrt(2/tau_m)*xi : volt (unless refractory)
    dI_syn/dt = -I_syn / tau_syn : volt   # fast (AMPA) synaptic input
    da/dt = -a / tau_adapt : volt         # adaptation

    # apical dendrite
    dv_d/dt = (v_rest - v_d + g_to_dend*(v - v_d) + I_td + I_ca) / tau_d : volt
    dI_td/dt = -I_td / tau_syn : volt     # fast (AMPA) top-down input
    I_ca = ca_drive * int(t < ca_end) : volt   # Ca2+ current, on during a Ca2+ spike
    ca_end : second                       # the current Ca2+ spike lasts until then

    ensemble : integer (constant)         # the ensemble this neuron belongs to
    stimulated : 1                        # 1 while the neuron receives the stimulus
    '''
    # Each somatic spike back-propagates into the dendrite (v_d += bAP).
    # A Ca2+ spike starts when the dendrite crosses v_ca_threshold, unless the
    # dendrite is still in a Ca2+ spike or in the pause after one.
    main = NeuronGroup(N_main, main_eqs, method='euler',
                       threshold='v > v_threshold', reset='v = v_reset; a += b_adapt; v_d += bAP',
                       refractory=t_ref,
                       events={'ca_spike': 'v_d > v_ca_threshold and t > ca_end + t_ca_ref'})
    main.run_on_event('ca_spike', 'ca_end = t + T_ca')
    main.ensemble = 'i // n_per_ens'
    main.v      = 'v_rest + rand()*5*mV'
    main.v_d    = v_rest
    main.ca_end = -1*second

    top_eqs = '''
    dv/dt = (v_rest - v + I_syn - a) / tau_m + sigma*sqrt(2/tau_m)*xi : volt (unless refractory)
    dI_syn/dt = -I_syn / tau_syn : volt
    da/dt = -a / tau_adapt : volt
    ensemble : integer (constant)         # the pool this neuron belongs to
    '''
    top = NeuronGroup(N_top, top_eqs, method='euler',
                      threshold='v > v_threshold', reset='v = v_reset; a += b_adapt',
                      refractory=t_ref)
    top.ensemble = 'i // n_per_pool'
    top.v = 'v_rest + rand()*5*mV'

    # --- inputs to the main layer ---
    background = PoissonInput(main, 'I_syn', N=n_bg, rate=rate_bg, weight=J_bg)
    stimulus   = PoissonInput(main, 'I_syn', N=n_stim, rate=rate_stim, weight='J_stim * stimulated')

    # --- synapses ---
    # main -> main: dense inside an ensemble, sparse between ensembles
    lateral = Synapses(main, main, on_pre='I_syn_post += J_lat', delay=delay_local)
    lateral.connect(condition='i != j and ensemble_pre == ensemble_post', p=p_within)
    lateral.connect(condition='ensemble_pre != ensemble_post', p=p_between)

    # main ensemble k -> top pool k
    up = Synapses(main, top, on_pre='I_syn_post += J_up', delay=delay_loop)
    up.connect(condition='ensemble_pre == ensemble_post', p=p_up)

    # top -> top inside a pool. A neuron that is still refractory ignores the input;
    # otherwise the first neuron to fire is pushed over threshold again by its own volley.
    top_lateral = Synapses(top, top, on_pre='I_syn_post += J_top_lat * int(not_refractory_post)',
                           delay=delay_local)
    top_lateral.connect(condition='i != j and ensemble_pre == ensemble_post')

    # top pool k -> dendrites of main ensemble k. Left out in the control condition.
    if top_down:
        down = Synapses(top, main, on_pre='I_td_post += J_td', delay=delay_loop)
        down.connect(condition='ensemble_pre == ensemble_post')

    # --- record ---
    main_spikes = SpikeMonitor(main)
    top_spikes  = SpikeMonitor(top)
    ca_spikes   = EventMonitor(main, 'ca_spike')

    # --- run the protocol ---
    net = Network(collect())                # collect() gathers every Brian object created above
    net.run(t_pre)
    main.stimulated[stim_neurons] = 1       # stimulus on
    net.run(t_stim)
    main.stimulated = 0                     # stimulus off
    net.run(t_post)

    main_t, main_i = main_spikes.t/ms, np.array(main_spikes.i)
    return dict(stim_neurons = stim_neurons,
                trains = [main_t[main_i == n] for n in stim_neurons],   # spike times of each stimulated neuron
                main_t = main_t, main_i = main_i,
                top_t  = top_spikes.t/ms,  top_i  = np.array(top_spikes.i),
                ca_t   = ca_spikes.t/ms,   ca_i   = np.array(ca_spikes.i))


# =============================================================================
# ANALYSIS (all times in ms, plain numbers)
# =============================================================================

T_total = float((t_pre + t_stim + t_post)/ms)
t_on    = float(t_pre/ms)
t_off   = float((t_pre + t_stim)/ms)
skip    = float(t_skip/ms)
epochs  = {'pre':      (skip, t_on),
           'stimulus': (t_on + skip, t_off),
           'post':     (t_off + skip, T_total)}
dt_A    = 0.5             # ms, time step of the activity traces A_i(t)


def activity_traces(res, t0=0, t1=T_total):
    """A_i(t) of the stimulated neurons from t0 to t1 (ms): their spikes in that window,
    smoothed with a causal exponential. Spikes before t0 are left out, so a window
    without spikes has no activity (rather than the decaying tails of earlier spikes)."""
    n_bins = int(round((t1 - t0)/dt_A))
    trains = np.zeros((len(res['trains']), n_bins))
    for row, t in enumerate(res['trains']):
        bins = ((t[(t >= t0) & (t < t1)] - t0) / dt_A).astype(int)
        np.add.at(trains[row], np.minimum(bins, n_bins - 1), 1)
    return lfilter([1], [1, -np.exp(-dt_A/float(tau_A/ms))], trains, axis=1)


def r_sync(res, t0, t1):
    """R_sync of the stimulated neurons from t0 to t1 (ms). Silent neurons stay in the
    population, so with k of N neurons firing R_sync is at most k/N.
    NaN if fewer than min_active neurons fire in the window."""
    a = activity_traces(res, t0, t1)
    if np.count_nonzero(a.any(axis=1)) < min_active:
        return np.nan
    return np.var(a.mean(axis=0)) / np.mean(np.var(a, axis=1))


def r_sync_fine(res, t0, t1):
    """Mean R_sync over consecutive T_window windows from t0 to t1 (ms),
    skipping windows in which fewer than min_active neurons fire."""
    T = float(T_window/ms)
    values = [r_sync(res, a, a + T) for a in np.arange(t0, t1 - T + 1, T)]
    values = [r for r in values if not np.isnan(r)]
    return np.mean(values) if values else np.nan


def rate(times, ids, neurons, t0, t1):
    """Mean rate (Hz) of the given events of these neurons between t0 and t1 (ms)."""
    mine = np.isin(ids, neurons) & (times >= t0) & (times < t1)
    return mine.sum() / (len(neurons) * (t1 - t0)/1000)


def events_and_bursts(res, t0, t1):
    """Event rate (Hz) of the stimulated neurons between t0 and t1 (ms), and the fraction
    of events that are bursts. An event is a lone spike or a whole burst."""
    n_events = n_bursts = 0
    for t in res['trains']:
        first = np.diff(t, prepend=-np.inf) > burst_isi/ms     # first spike of each event
        size  = np.diff(np.append(np.flatnonzero(first), len(t)))
        in_window = (t[first] >= t0) & (t[first] < t1)
        n_events += in_window.sum()
        n_bursts += (in_window & (size >= 2)).sum()
    event_rate = n_events / (len(res['trains']) * (t1 - t0)/1000)
    return event_rate, (n_bursts / n_events if n_events else np.nan)


def readout(trials):
    """Every measure in every epoch, one value per trial: {epoch: {measure: array}}."""
    out = {e: {} for e in epochs}
    for res in trials:
        for e, (t0, t1) in epochs.items():
            events, burst_fraction = events_and_bursts(res, t0, t1)
            values = {'spikes': rate(res['main_t'], res['main_i'], res['stim_neurons'], t0, t1),
                      'events': events,
                      'bursts': burst_fraction,
                      'Ca2+':   rate(res['ca_t'], res['ca_i'], res['stim_neurons'], t0, t1),
                      'R_sync': r_sync(res, t0, t1),
                      'fine':   r_sync_fine(res, t0, t1)}
            for m, v in values.items():
                out[e].setdefault(m, []).append(v)
    return {e: {m: np.array(v) for m, v in d.items()} for e, d in out.items()}


def mean_sd(x):
    """Mean and SD over the trials in which x is defined, and how many those are."""
    x = x[~np.isnan(x)]
    return (x.mean(), x.std(), len(x)) if len(x) else (np.nan, np.nan, 0)


def print_summary(readouts):
    def r_text(x):
        m, s, n = mean_sd(x)
        if n == 0:
            return 'n/a'
        return f'{m:.3f} ± {s:.3f}' + ('' if n == n_trials else f' (n={n})')

    print(f'\nStimulated neurons: {n_per_ens} in every condition '
          f'(independent firing gives R_sync ~ {1/n_per_ens:.3f}); {n_trials} trials per condition.')
    print('Epochs: ' + ', '.join(f'{e} {t0:.0f}-{t1:.0f} ms' for e, (t0, t1) in epochs.items())
          + f' (the first {skip:.0f} ms of each left out).')
    print('Rates in Hz per stimulated neuron, mean over trials. Events: a lone spike or a whole burst counts once.')
    print(f'R_sync over the whole epoch, and as the mean over {T_window/ms:.0f} ms windows: '
          f'mean ± SD over trials; n = trials in which at least {min_active} neurons fired.\n')
    T_label = f'{T_window/ms:.0f} ms'
    print(f'{"condition":<24}{"epoch":<10}{"spikes":>8}{"events":>8}{"bursts":>8}{"Ca2+":>7}'
          f'   {"R_sync":<22}{T_label}')
    for name, r in readouts.items():
        for e in epochs:
            label = name if e == 'pre' else ''
            m = {k: mean_sd(v)[0] for k, v in r[e].items()}
            print(f'{label:<24}{e:<10}{m["spikes"]:>8.1f}{m["events"]:>8.1f}{m["bursts"]:>8.0%}'
                  f'{m["Ca2+"]:>7.1f}   {r_text(r[e]["R_sync"]):<22}{r_text(r[e]["fine"])}')
        print()


def plot(results, readouts):
    names = list(results)
    n_rows = 5
    fig = plt.figure(figsize=(5*len(names), 13.5))
    grid = fig.add_gridspec(n_rows, len(names), height_ratios=[1, 1.6, 0.8, 0.8, 1.1])
    axes = np.empty((n_rows, len(names)), dtype=object)
    for row in range(n_rows):
        for col in range(len(names)):
            # rows 0-3 share the time axis; the bottom row has the epochs on its x axis
            if row < n_rows - 1:
                share_x = axes[0, 0] if (row, col) != (0, 0) else None
            else:
                share_x = axes[row, 0] if col > 0 else None
            axes[row, col] = fig.add_subplot(grid[row, col], sharex=share_x,
                                             sharey=axes[row, 0] if col > 0 else None)

    chance = 1/n_per_ens
    jitter = np.random.default_rng(0)
    for col, name in enumerate(names):
        res = results[name][0]                     # the first trial, for rasters and time courses
        ax_top, ax_main, ax_rate, ax_sync, ax_epochs = axes[:, col]
        traces = activity_traces(res)
        t_traces = np.arange(traces.shape[1]) * dt_A

        # top layer raster, one band per pool
        ax_top.plot(res['top_t'], res['top_i'], '.', color='C3', markersize=1)
        ax_top.set_title(name)

        # main layer raster: stimulated neurons in blue, Ca2+ spikes in orange
        stim = np.isin(res['main_i'], res['stim_neurons'])
        ax_main.plot(res['main_t'][~stim], res['main_i'][~stim], '.', color='0.6', markersize=1)
        ax_main.plot(res['main_t'][stim], res['main_i'][stim], '.', color='C0', markersize=1)
        ax_main.plot(res['ca_t'], res['ca_i'], '|', color='C1', markersize=3)

        for k in range(1, n_ensembles):
            ax_top.axhline(k*n_per_pool - 0.5, color='0.8', lw=0.5)
            ax_main.axhline(k*n_per_ens - 0.5, color='0.8', lw=0.5)

        # population rate of the stimulated neurons (mean trace / tau_A)
        ax_rate.plot(t_traces, traces.mean(axis=0) / float(tau_A/second), color='C2', lw=0.6)

        # R_sync in a sliding window; gaps where fewer than min_active neurons fire
        step = 10                                              # ms
        starts = np.arange(0, T_total - T_window/ms + 1, step)
        ax_sync.plot(starts + T_window/ms/2,
                     [r_sync(res, t0, t0 + T_window/ms) for t0 in starts], color='C4')
        ax_sync.axhline(chance, color='0.5', ls=':', lw=0.8)

        for ax in axes[:-1, col]:
            ax.axvspan(t_on, t_off, color='0.9', zorder=0)    # stimulus on

        # R_sync over each epoch, all trials: bar = mean, whisker = SD, dots = single trials
        for x, e in enumerate(epochs):
            values = readouts[name][e]['R_sync']
            m, s, n = mean_sd(values)
            if n == 0:
                ax_epochs.text(x, 0, 'n/a', ha='center', va='bottom', color='0.3')
                continue
            ax_epochs.bar(x, m, width=0.6, color='C4', alpha=0.35, zorder=1)
            ax_epochs.errorbar(x, m, yerr=s, color='0.2', lw=1, capsize=4, zorder=3)
            valid = values[~np.isnan(values)]
            ax_epochs.scatter(x + jitter.uniform(-0.18, 0.18, n), valid, s=8, color='C4', zorder=2)
            label = f'{m:.3f}' + ('' if n == n_trials else f'\nn={n}')
            ax_epochs.text(x, max(m + s, valid.max()), label, ha='center', va='bottom',
                           color='0.2', fontsize=9)
        ax_epochs.axhline(chance, color='0.5', ls=':', lw=0.8)
        ax_epochs.set_xticks(range(len(epochs)))
        ax_epochs.set_xticklabels([f'{e}\n{t0:.0f}–{t1:.0f} ms' for e, (t0, t1) in epochs.items()])
        ax_epochs.set_xlim(-0.6, len(epochs) - 0.4)

        if col > 0:
            for ax in axes[:, col]:
                ax.tick_params(labelleft=False)
    for ax in axes[:3].ravel():
        ax.tick_params(labelbottom=False)
    for ax in axes[3]:
        ax.set_xlabel('Time (ms)')

    axes[0, 0].set_ylabel('Top neuron')
    axes[1, 0].set_ylabel('Main neuron')
    axes[2, 0].set_ylabel('Rate (Hz)\nstimulated')
    axes[3, 0].set_ylabel(f'R_sync\n{T_window/ms:.0f} ms window')
    axes[4, 0].set_ylabel(f'R_sync per epoch\n(mean ± SD, {n_trials} trials)')
    axes[0, 0].set_ylim(-1, N_top)
    axes[1, 0].set_ylim(-1, N_main)
    axes[3, 0].set_ylim(0, 1)
    top = max(np.nanmax(readouts[name][e]['R_sync'], initial=0) for name in names for e in epochs)
    axes[4, 0].set_ylim(0, 1.3*max(top, chance))
    fig.suptitle(f'Rows 1-4: one trial (seed {rng_seed}). Grey: stimulus on.  Blue: stimulated neurons.  '
                 'Orange: dendritic Ca2+ spikes.  Dotted: R_sync of independent neurons.\n'
                 f'Bottom: R_sync over each epoch (first {skip:.0f} ms left out), '
                 'as in Zemliak et al.  Bar: mean.  Whisker: SD.  Dots: single trials.')
    fig.tight_layout()
    return fig


# =============================================================================
# RUN
# =============================================================================

if __name__ == '__main__':
    ensemble_0 = np.arange(n_per_ens)
    n_each     = n_per_ens // n_ensembles      # same total, spread evenly over the ensembles
    spread     = np.concatenate([k*n_per_ens + np.arange(n_each) for k in range(n_ensembles)])

    conditions = {'familiar':              dict(stim_neurons=ensemble_0, top_down=True),
                  'unfamiliar':            dict(stim_neurons=spread,     top_down=True),
                  'familiar, no top-down': dict(stim_neurons=ensemble_0, top_down=False)}

    results = {}
    for name, condition in conditions.items():
        print(f'simulating: {name} ({n_trials} trials)')
        results[name] = [simulate(**condition, trial_seed=rng_seed + k) for k in range(n_trials)]
    readouts = {name: readout(trials) for name, trials in results.items()}

    print_summary(readouts)
    fig = plot(results, readouts)
    fig.savefig(os.path.splitext(__file__)[0] + '.png', dpi=120)   # next to this script
    plt.show()
