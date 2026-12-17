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

# --- apical dendrite of the main neurons ---
tau_d       = 10*ms       # dendritic membrane time constant
g_couple    = 0.1         # soma-dendrite coupling, relative to each compartment's leak
E_nmda      = 0*mV        # NMDA reversal potential
Mg          = 1.0         # extracellular Mg2+ in mM: sets how strongly NMDA is blocked near rest
tau_nmda    = 80*ms       # decay of NMDA receptor activation
v_plateau   = -40*mV      # readout only: a dendrite above this counts as "in a plateau"

# --- connections ---
# AMPA weights are the peak of the PSP they cause at the soma.
# NMDA weights are the conductance of one synapse, relative to the dendrite's leak.
p_within    = 0.4         # main -> main, same ensemble
p_between   = 0.03        # main -> main, different ensembles
w_lat_ampa  = 0.4*mV      # main -> main, fast part, on the soma
w_lat_nmda  = 0.05        # main -> main, slow part, on the dendrite
p_up        = 0.5         # main ensemble k -> top pool k
w_up        = 1.5*mV
w_top_lat   = 2*mV        # top -> top inside a pool, all-to-all: makes the pool fire as one volley
w_td        = 0.1         # top pool k -> dendrites of ensemble k, all-to-all, NMDA.
                          # All 50 synapses active: plateau near -20 mV

# --- delays ---
delay_local = 1*ms        # inside a layer
delay_loop  = 5*ms        # main -> top, and top -> main dendrite

# --- inputs to the main layer: many weak, independent Poisson inputs per neuron ---
n_bg        = 500         # background inputs: every main neuron, always on
rate_bg     = 2*Hz
w_bg        = 0.5*mV
n_stim      = 100         # stimulus inputs: only stimulated neurons, only during the stimulus
rate_stim   = 5*Hz
w_stim      = 0.5*mV

# --- protocol ---
t_pre       = 300*ms      # before the stimulus
t_stim      = 1000*ms     # stimulus on
t_post      = 400*ms      # after the stimulus
t_early     = 50*ms       # start of the stimulus, before the top-down signal arrives
rng_seed    = 1

# --- readout ---
tau_A       = 5*ms        # smoothing of the spike trains for R_sync
T_window    = 50*ms       # sliding window for the R_sync time course (plot only)


# =============================================================================
# NETWORK
# =============================================================================

def psp_to_jump(peak):
    """Synaptic current jump that gives a PSP with this peak at the soma."""
    t_peak = tau_m*tau_syn/(tau_m - tau_syn) * log(tau_m/tau_syn)
    shape  = tau_syn/(tau_m - tau_syn) * (exp(-t_peak/tau_m) - exp(-t_peak/tau_syn))
    return peak / shape


def simulate(stim_neurons, top_down=True):
    """Build the network, run the protocol, and return spikes and dendritic voltages (times in ms)."""
    start_scope()
    seed(rng_seed)

    # current jumps that give the PSP peaks set above
    J_lat, J_up, J_top_lat = psp_to_jump(w_lat_ampa), psp_to_jump(w_up), psp_to_jump(w_top_lat)
    J_bg, J_stim           = psp_to_jump(w_bg), psp_to_jump(w_stim)

    # --- neurons ---
    main_eqs = '''
    # soma
    dv/dt = (v_rest - v + I_syn - a + g_couple*(v_d - v)) / tau_m + sigma*sqrt(2/tau_m)*xi : volt (unless refractory)
    dI_syn/dt = -I_syn / tau_syn : volt   # fast (AMPA) synaptic input
    da/dt = -a / tau_adapt : volt         # adaptation

    # apical dendrite
    dv_d/dt = (v_rest - v_d + g_couple*(v - v_d) + I_nmda) / tau_d : volt
    I_nmda = (w_td*s_td + w_lat_nmda*s_lat) * mg_unblocked * (E_nmda - v_d) : volt
    mg_unblocked = 1 / (1 + Mg/3.57 * exp(-0.062*v_d/mV)) : 1   # fraction of NMDA receptors not blocked
    s_td : 1                              # summed NMDA activation of the top-down synapses
    s_lat : 1                             # summed NMDA activation of the lateral synapses

    ensemble : integer (constant)         # the ensemble this neuron belongs to
    stimulated : 1                        # 1 while the neuron receives the stimulus
    '''
    main = NeuronGroup(N_main, main_eqs, method='euler',
                       threshold='v > v_threshold', reset='v = v_reset; a += b_adapt',
                       refractory=t_ref)
    main.ensemble = 'i // n_per_ens'
    main.v   = 'v_rest + rand()*5*mV'
    main.v_d = v_rest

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
    # Every NMDA synapse has its own activation s between 0 and 1. A spike sets it to 1
    # (the receptors saturate, so more spikes cannot activate a synapse further), and it
    # decays with tau_nmda. The dendrite receives the sum over its synapses ("summed").
    nmda_synapse = '''
    ds/dt = -s / tau_nmda : 1 (clock-driven)
    '''

    # main -> main: dense inside an ensemble, sparse between ensembles.
    # Each spike has a fast AMPA part on the soma and a slow NMDA part on the dendrite.
    lateral = Synapses(main, main, model=nmda_synapse + 's_lat_post = s : 1 (summed)',
                       on_pre='I_syn_post += J_lat; s = 1', delay=delay_local)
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

    # top pool k -> dendrites of main ensemble k (NMDA). Left out in the control condition.
    if top_down:
        down = Synapses(top, main, model=nmda_synapse + 's_td_post = s : 1 (summed)',
                        on_pre='s = 1', delay=delay_loop)
        down.connect(condition='ensemble_pre == ensemble_post')

    # --- record ---
    main_spikes = SpikeMonitor(main)
    top_spikes  = SpikeMonitor(top)
    dendrites   = StateMonitor(main, 'v_d', record=True, dt=1*ms)

    # --- run the protocol ---
    net = Network(collect())                # collect() gathers every Brian object created above
    net.run(t_pre)
    main.stimulated[stim_neurons] = 1       # stimulus on
    net.run(t_stim)
    main.stimulated = 0                     # stimulus off
    net.run(t_post)

    return dict(stim_neurons = stim_neurons,
                main_t = main_spikes.t/ms, main_i = np.array(main_spikes.i),
                top_t  = top_spikes.t/ms,  top_i  = np.array(top_spikes.i),
                v_d_t  = dendrites.t/ms,   v_d    = dendrites.v_d/mV)


# =============================================================================
# ANALYSIS (all times in ms, plain numbers)
# =============================================================================

T_total = float((t_pre + t_stim + t_post)/ms)
t_on    = float(t_pre/ms)
t_off   = float((t_pre + t_stim)/ms)
windows = {'before': (0, t_on),
           'early':  (t_on, t_on + float(t_early/ms)),
           'late':   (t_on + float(t_early/ms), t_off),
           'after':  (t_off, T_total)}
dt_A    = 0.5             # ms, time step of the activity traces A_i(t)


def activity_traces(res):
    """A_i(t) of the stimulated neurons: spike trains smoothed with a causal exponential."""
    trains = np.zeros((len(res['stim_neurons']), int(T_total/dt_A)))
    for row, n in enumerate(res['stim_neurons']):
        bins = (res['main_t'][res['main_i'] == n] / dt_A).astype(int)
        np.add.at(trains[row], bins, 1)
    return lfilter([1], [1, -np.exp(-dt_A/float(tau_A/ms))], trains, axis=1)


def r_sync(traces, t0, t1):
    """R_sync of the traces between t0 and t1 (ms). NaN if no neuron fires."""
    a = traces[:, int(t0/dt_A):int(t1/dt_A)]
    single = np.mean(np.var(a, axis=1))
    return np.var(a.mean(axis=0)) / single if single > 0 else np.nan


def rate(res, t0, t1):
    """Mean firing rate (Hz) of the stimulated neurons between t0 and t1 (ms)."""
    stim = np.isin(res['main_i'], res['stim_neurons'])
    n_spikes = np.sum(stim & (res['main_t'] >= t0) & (res['main_t'] < t1))
    return n_spikes / (len(res['stim_neurons']) * (t1 - t0)/1000)


def gate_open(res):
    """For each ensemble: True at every ms in which more than half of its dendrites are in a plateau."""
    in_plateau = res['v_d'] > v_plateau/mV
    return [in_plateau[k*n_per_ens:(k+1)*n_per_ens].mean(axis=0) > 0.5
            for k in range(n_ensembles)]


def print_summary(results):
    print(f'\nStimulated neurons: {n_per_ens} in every condition '
          f'(independent firing gives R_sync ~ {1/n_per_ens:.3f})')
    print(f'Stimulus from {t_on:.0f} to {t_off:.0f} ms; "early" = first {t_early/ms:.0f} ms of it.\n')
    print(f'{"condition":<24}{"window":<8}{"rate (Hz)":>10}{"R_sync":>9}')
    for name, res in results.items():
        traces = activity_traces(res)
        for w, (t0, t1) in windows.items():
            label = name if w == 'before' else ''
            print(f'{label:<24}{w:<8}{rate(res, t0, t1):>10.1f}{r_sync(traces, t0, t1):>9.3f}')
        opened = [(k, res['v_d_t'][np.argmax(g)], g.mean()) for k, g in enumerate(gate_open(res)) if g.any()]
        if opened:
            for k, t, fraction in opened:
                print(f'{"":<24}ensemble {k}: first plateau at {t:.0f} ms ({t - t_on:+.0f} ms from '
                      f'stimulus onset), in plateau {fraction*T_total:.0f} ms in total')
        else:
            print(f'{"":<24}no plateau')
        print()


def plot(results):
    names = list(results)
    fig, axes = plt.subplots(4, len(names), figsize=(5*len(names), 11), sharex=True,
                             sharey='row', gridspec_kw={'height_ratios': [1, 1.6, 0.8, 0.8]})
    for col, name in enumerate(names):
        res = results[name]
        ax_top, ax_main, ax_rate, ax_sync = axes[:, col]
        traces = activity_traces(res)
        t_traces = np.arange(traces.shape[1]) * dt_A

        # top layer raster, one band per pool
        ax_top.plot(res['top_t'], res['top_i'], '.', color='C3', markersize=1)
        ax_top.set_title(name)

        # main layer raster: stimulated neurons in blue, gold where an ensemble is in a plateau
        for k, g in enumerate(gate_open(res)):
            ax_main.fill_between(res['v_d_t'], k*n_per_ens, (k+1)*n_per_ens, where=g,
                                 color='gold', alpha=0.4, lw=0)
        stim = np.isin(res['main_i'], res['stim_neurons'])
        ax_main.plot(res['main_t'][~stim], res['main_i'][~stim], '.', color='0.6', markersize=1)
        ax_main.plot(res['main_t'][stim], res['main_i'][stim], '.', color='C0', markersize=1)

        for k in range(1, n_ensembles):
            ax_top.axhline(k*n_per_pool - 0.5, color='0.8', lw=0.5)
            ax_main.axhline(k*n_per_ens - 0.5, color='0.8', lw=0.5)

        # population rate of the stimulated neurons (mean trace / tau_A)
        ax_rate.plot(t_traces, traces.mean(axis=0) / float(tau_A/second), color='C2', lw=0.6)

        # R_sync in a sliding window
        step = 10                                              # ms
        starts = np.arange(0, T_total - T_window/ms + 1, step)
        ax_sync.plot(starts + T_window/ms/2,
                     [r_sync(traces, t0, t0 + T_window/ms) for t0 in starts], color='C4')
        ax_sync.axhline(1/len(res['stim_neurons']), color='0.5', ls=':', lw=0.8)

        for ax in axes[:, col]:
            ax.axvspan(t_on, t_off, color='0.9', zorder=0)    # stimulus on
    axes[0, 0].set_ylabel('Top neuron')
    axes[1, 0].set_ylabel('Main neuron')
    axes[2, 0].set_ylabel('Rate (Hz)\nstimulated')
    axes[3, 0].set_ylabel(f'R_sync\n{T_window/ms:.0f} ms window')
    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')
    axes[0, 0].set_ylim(-1, N_top)
    axes[1, 0].set_ylim(-1, N_main)
    axes[3, 0].set_ylim(0, 1)
    fig.suptitle(f'Grey: stimulus on.  Gold: more than half of an ensemble\'s dendrites above '
                 f'{v_plateau/mV:.0f} mV.  Blue: stimulated neurons.  Dotted: R_sync of independent neurons.')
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
        print(f'simulating: {name}')
        results[name] = simulate(**condition)

    print_summary(results)
    fig = plot(results)
    fig.savefig(os.path.splitext(__file__)[0] + '.png', dpi=120)   # next to this script
    plt.show()
