/* Run VIC's CESM driver from the Python coupling loop in cesm.py.
 *
 * Python passes the clock and NumPy grids, and VIC keeps its state between
 * calls. Soil fields are read here in C, so their layout comes from VIC's own
 * headers rather than from a Python copy of soil_con_struct, which can fall
 * out of step with the C struct.
 */
#include <vic_driver_cesm.h>

extern domain_struct global_domain, local_domain;
extern soil_con_struct *soil_con;
extern x2l_data_struct *x2l_vic;
extern double ***out_data;
extern stream_struct *output_streams;
extern option_struct options;
extern global_param_struct global_param;
extern dmy_struct dmy_current;

static vic_clock clock_state;
static case_metadata metadata;

static void set_clock(int year, int month, int day, int seconds) {
    clock_state.current_year = year;
    clock_state.current_month = month;
    clock_state.current_day = day;
    clock_state.current_dayseconds = seconds;
}

int bridge_initialize(int communicator, int year, int month, int day, int seconds,
                      int timestep) {
    /* mpi4py passes the VIC worker communicator as a Fortran handle. */
    MPI_Fint comm = communicator;
    set_clock(year, month, day, seconds);
    clock_state.timestep = timestep;
    strcpy(clock_state.calendar, "PROLEPTIC_GREGORIAN");
    strcpy(metadata.caseid, "state");
    strcpy(metadata.starttype, "startup");
    strcpy(metadata.casedesc, "VIC-MF6");
    initialize_log();
    initialize_vic_cesm_mpi(&comm);
    int result = vic_cesm_init(&clock_state, &metadata);
    if (options.CARBON || options.LAKES || options.SNOW_BAND != 1) {
        log_err("VIC-MF6 CESM supports one snow band, no lakes and no carbon.");
    }
    return result;
}

void bridge_shape(int *shape) {
    shape[0] = (int)global_domain.n_ny;
    shape[1] = (int)global_domain.n_nx;
}

void bridge_begin_window(int n, const double *heads, int steps) {
    /* Close the history record at this window boundary, even for a short final window. */
    set_alarm(&dmy_current, FREQ_NSTEPS, &steps, &output_streams[0].agg_alarm);
    /* i indexes this rank's soil cells. io_idx locates each one on the full head grid. */
    for (size_t i = 0; i < local_domain.ncells_active; i++) {
        size_t j = local_domain.locations[i].io_idx;
        if (j >= (size_t)n || !isfinite(heads[j])) {
            log_err("Every active VIC cell needs a mapped groundwater head.");
        }
        soil_con[i].gw_head_offset_m = heads[j];
        soil_con[i].gw_head_offset_valid = true;
    }
}

void bridge_weather(int n, const double *weather) {
    for (size_t i = 0; i < local_domain.ncells_active; i++) {
        size_t j = local_domain.locations[i].io_idx;
        /* Each of the seven forcing fields occupies one grid of n values.
         * Their order comes from WEATHER_FIELDS in cesm.py. */
        for (int k = 0; k < 7; k++) {
            if (!isfinite(weather[k * n + j])) {
                log_err("Nonfinite weather input.");
            }
        }
        double p = weather[2 * n + j], v = weather[5 * n + j];
        if (p <= 0 || v < 0 || v >= p || weather[n + j] < 0 || weather[6 * n + j] < 0) {
            log_err("Invalid pressure, precipitation, vapour pressure or wind.");
        }
        memset(&x2l_vic[i], 0, sizeof(x2l_vic[i]));
        x2l_vic[i].x2l_Sa_tbot = weather[j] + CONST_TKFRZ;
        /* VIC input is a depth per step (mm); CESM takes a rate (mm/s). */
        x2l_vic[i].x2l_Faxa_rainl = weather[n + j] / global_param.dt;
        x2l_vic[i].x2l_Sa_pbot = p * 1000.;
        /* Inverse of CESM's own q_to_vp conversion. */
        x2l_vic[i].x2l_Sa_shum = v * CONST_EPS / p;
        x2l_vic[i].x2l_Faxa_swndr = weather[3 * n + j];
        x2l_vic[i].x2l_Faxa_lwdn = weather[4 * n + j];
        x2l_vic[i].x2l_Sa_u = weather[6 * n + j];
        x2l_vic[i].x2l_Sa_z = 10.;
        x2l_vic[i].x2l_vars_set = true;
    }
}

int bridge_advance(int year, int month, int day, int seconds) {
    /* CESM expects the target time after this timestep. */
    set_clock(year, month, day, seconds);
    return vic_cesm_run(&clock_state);
}

/* Exchange and runoff are depths per step. Add them over the window;
 * positive exchange recharges groundwater and negative exchange supplies the soil.
 * Keep the largest absolute balance error so opposite errors cannot cancel. */
void bridge_accumulate(int n, double *total) {
    double *peak_error = total + 2 * (size_t)n;
    for (size_t i = 0; i < local_domain.ncells_active; i++) {
        size_t j = local_domain.locations[i].io_idx;
        double error = fabs(out_data[i][OUT_WATER_ERROR][0]);
        if (!isfinite(error)) {
            log_err("Nonfinite VIC water error.");
        }
        total[j] += out_data[i][OUT_GW_EXCHANGE][0];
        total[n + j] += out_data[i][OUT_RUNOFF][0];
        peak_error[j] = fmax(peak_error[j], error);
    }
}

int bridge_finalize(void) {
    char filename[MAXSTRING];
    /* Save the final state while VIC still owns the soil, snow and energy arrays. */
    vic_store(&dmy_current, filename);
    return vic_cesm_final(&clock_state);
}
