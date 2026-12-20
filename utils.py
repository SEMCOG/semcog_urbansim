import os
import time

import numpy as np
import orca
import pandas as pd
from sklearn.metrics import accuracy_score
from urbansim.models import (
    RegressionModel,
    SegmentedRegressionModel,
    MNLDiscreteChoiceModel,
    SegmentedMNLDiscreteChoiceModel,
    GrowthRateTransition,
)
from urbansim.utils import misc
import numbers
import logging
import hashlib
import shutil
import yaml
import subprocess


# ---------------------------------------------------------------------------
# Reproducibility: run-level seed + derived per-step random streams
# ---------------------------------------------------------------------------
def _stable_seed_int(x):
    """Deterministic integer from a seed-key component.

    Avoids Python's builtin ``hash()`` on strings, which is *salted per process*
    (PYTHONHASHSEED) and would therefore differ between runs — silently breaking
    reproducibility. Integers pass through; strings/other are hashed with a
    stable algorithm.
    """
    if isinstance(x, (int, np.integer)):
        return int(x) & 0xFFFFFFFFFFFFFFFF
    return int.from_bytes(hashlib.blake2b(str(x).encode(), digest_size=8).digest(), "big")


def get_rng(*key):
    """Return a NumPy ``Generator`` deterministically derived from the run-level
    ``random_seed`` injectable and ``key``.

    Usage: ``utils.get_rng("households_transition", year, large_area_id)``.

    Properties:
    - **Reproducible** — same ``random_seed`` + same ``key`` give the same
      stream in every run, regardless of execution order or parallelism.
    - **Independent** — different keys give statistically independent streams
      (``SeedSequence`` mixes the inputs), so per-(step, year, segment) streams
      do not interfere.
    - **Local** — a change in one place perturbs only that key's stream, leaving
      everything else identical (clean before/after and scenario comparisons).

    If ``random_seed`` is unset (e.g. a script that does not configure it),
    defaults to 271828 so behavior is still deterministic.
    """
    master = orca.get_injectable("random_seed") if orca.is_injectable("random_seed") else 271828
    entropy = [_stable_seed_int(master)] + [_stable_seed_int(k) for k in key]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def step_rng(name, *segment):
    """`get_rng` keyed on ``(name, current iteration year, *segment)``.

    Convenience for draw sites that don't carry the iteration year locally — it
    reads the current year from orca's ``year`` injectable. Pass a segment id
    (large area, MCD, model segment name, …) for per-segment locality.
    """
    year = orca.get_injectable("year") if orca.is_injectable("year") else 0
    return get_rng(name, year, *segment)


def first_existing_path(*paths):
    """Return the first path that exists; else the first listed (so a downstream
    error points at the canonical location).

    Lets the same code run where inputs are on the mounted network drives
    (``/mnt/hgfs/...``) OR copied locally (e.g. ``d_drive/forecast_inputs/...``)
    — list the production path first, the local fallback second.
    """
    for p in paths:
        if p and os.path.exists(p):
            return p
    return paths[0]


DEFAULT_RUNS_DIR = "/mnt/semcog_urbansim/runs"


def get_runs_dir():
    """Return the run directory, with an optional machine-local override.
    """
    runs_dir = os.environ.get("SEMCOG_RUNS_DIR") or DEFAULT_RUNS_DIR
    os.makedirs(runs_dir, exist_ok=True)
    return runs_dir


def get_run_filename():
    return os.path.join(get_runs_dir(), "run%d.h5" % misc.get_run_number())


def change_store(store_name):
    orca.add_injectable(
        "store", pd.HDFStore(os.path.join(misc.data_dir(), store_name), mode="r")
    )


def change_scenario(scenario):
    assert scenario in orca.get_injectable("scenario_inputs"), "Invalid scenario name"
    print("Changing scenario to '%s'" % scenario)
    orca.add_injectable("scenario", scenario)


def conditional_upzone(scenario, attr_name, upzone_name):
    scenario_inputs = orca.get_injectable("scenario_inputs")
    zoning_baseline = orca.get_table(scenario_inputs["baseline"]["zoning_table_name"])
    attr = zoning_baseline[attr_name]
    if scenario != "baseline":
        zoning_scenario = orca.get_table(scenario_inputs[scenario]["zoning_table_name"])
        upzone = zoning_scenario[upzone_name].dropna()
        attr = pd.concat([attr, upzone], axis=1).max(skipna=True, axis=1)
    return attr


def enable_logging():
    from urbansim.utils import logutil

    logutil.set_log_level(logutil.logging.INFO)
    logutil.log_to_stream()


def deal_with_nas(df):
    df_cnt = len(df)
    fail = False

    df = df.replace([np.inf, -np.inf], np.nan)
    # df[df.isnull().any(axis=1)].to_csv('nulls.csv')
    for col in df.columns:
        s_cnt = df[col].count()
        if df_cnt != s_cnt:
            fail = True
            print(
                "Found %d nas or inf (out of %d) in column %s"
                % (df_cnt - s_cnt, df_cnt, col)
            )

    assert not fail, "NAs were found in dataframe, please fix"
    return df


def fill_nas_from_config(dfname, df):
    df_cnt = len(df)
    fillna_config = orca.get_injectable("fillna_config")
    fillna_config_df = fillna_config[dfname]
    for fname in fillna_config_df:
        filltyp, dtyp = fillna_config_df[fname]
        s_cnt = df[fname].count()
        fill_cnt = df_cnt - s_cnt
        if filltyp == "zero":
            val = 0
        elif filltyp == "mode":
            val = df[fname].dropna().value_counts().idxmax()
        elif filltyp == "median":
            val = df[fname].dropna().quantile()
        else:
            assert 0, "Fill type not found!"
        print(
            "Filling column {} with value {} ({} values)".format(fname, val, fill_cnt)
        )
        df[fname] = df[fname].fillna(val).astype(dtyp)
    return df


def to_frame(tables, cfg, additional_columns=[]):
    cfg = yaml_to_class(cfg).from_yaml(str_or_buffer=cfg)
    tables = [t for t in tables if t is not None]
    columns = misc.column_list(tables, cfg.columns_used()) + additional_columns
    if len(tables) > 1:
        df = orca.merge_tables(target=tables[0].name, tables=tables, columns=columns)
    else:
        df = tables[0].to_frame(columns)
    df = deal_with_nas(df)
    return df


def yaml_to_class(cfg):
    import yaml

    model_type = yaml.load(open(cfg), Loader=yaml.FullLoader)["model_type"]
    return {
        "regression": RegressionModel,
        "segmented_regression": SegmentedRegressionModel,
        "discretechoice": MNLDiscreteChoiceModel,
        "segmented_discretechoice": SegmentedMNLDiscreteChoiceModel,
    }[model_type]


def hedonic_simulate(cfg, tbl, nodes, out_fname):
    cfg = misc.config(cfg)
    df = to_frame([tbl, nodes], cfg)
    price_or_rent, _ = yaml_to_class(cfg).predict_from_cfg(df, cfg)

    if price_or_rent.replace([np.inf, -np.inf], np.nan).isnull().sum() > 0:
        print(
            "Hedonic output %d nas or inf (out of %d) in column %s"
            % (
                price_or_rent.replace([np.inf, -np.inf], np.nan).isnull().sum(),
                len(price_or_rent),
                out_fname,
            )
        )
    price_or_rent.loc[price_or_rent > 700] = 700
    price_or_rent.loc[price_or_rent < 1] = 1
    tbl.update_col_from_series(out_fname, price_or_rent, cast=True)


def lcm_simulate(
    cfg, choosers, buildings, nodes, out_fname, supply_fname, vacant_fname
):
    """
    Simulate the location choices for the specified choosers

    Parameters
    ----------
    cfg : string
        The name of the yaml config file from which to read the location
        choice model.
    choosers : DataFrame
        A dataframe of agents doing the choosing.
    buildings : DataFrame
        A dataframe of buildings which the choosers are locating in and which
        have a supply.
    nodes : DataFrame
        A land use dataset to give neighborhood info around the buildings -
        will be joined to the buildings.
    out_dfname : string
        The name of the dataframe to write the simulated location to.
    out_fname : string
        The column name to write the simulated location to.
    supply_fname : string
        The string in the buildings table that indicates the amount of
        available units there are for choosers, vacant or not.
    vacant_fname : string
        The string in the buildings table that indicates the amount of vacant
        units there will be for choosers.
    """
    cfg = misc.config(cfg)

    choosers_df = to_frame([choosers], cfg, additional_columns=[out_fname])
    locations_df = to_frame([buildings, nodes], cfg, [supply_fname, vacant_fname])

    available_units = buildings[supply_fname]
    vacant_units = buildings[vacant_fname]

    print("There are %d total available units" % available_units.sum())
    print("    and %d total choosers" % len(choosers))
    print(
        "    but there are %d overfull buildings" % len(vacant_units[vacant_units < 0])
    )

    vacant_units = vacant_units[vacant_units > 0]
    units = locations_df.loc[
        np.repeat(vacant_units.index.values, vacant_units.values.astype("int"))
    ].reset_index()

    print("    for a total of %d temporarily empty units" % vacant_units.sum())
    print("    in %d buildings total in the region" % len(vacant_units))

    movers = choosers_df[choosers_df[out_fname] == -1]

    if len(movers) > vacant_units.sum():
        print("WARNING: Not enough locations for movers")
        print("    reducing locations to size of movers for performance gain")
        movers = movers.head(vacant_units.sum())

    new_units, _ = yaml_to_class(cfg).predict_from_cfg(movers, units, cfg)

    # new_units returns nans when there aren't enough units,
    # get rid of them and they'll stay as -1s
    new_units = new_units.dropna()

    # go from units back to buildings
    new_buildings = pd.Series(
        units.loc[new_units.values][out_fname].values, index=new_units.index
    )

    choosers.update_col_from_series(out_fname, new_buildings, cast=True)
    _print_number_unplaced(choosers, out_fname)

    vacant_units = buildings[vacant_fname]
    print("    and there are now %d empty units" % vacant_units.sum())
    print("    and %d overfull buildings" % len(vacant_units[vacant_units < 0]))


def simple_relocation(choosers, relocation_rate, fieldname):
    print("Total agents: %d" % len(choosers))
    _print_number_unplaced(choosers, fieldname)

    print("Assinging for relocation...")
    chooser_ids = step_rng("simple_relocation", fieldname).choice(
        choosers.index, size=int(relocation_rate * len(choosers)), replace=False
    )
    choosers.update_col_from_series(fieldname, pd.Series(-1, index=chooser_ids))

    _print_number_unplaced(choosers, fieldname)


def simple_transition(tbl, rate, location_fname):
    transition = GrowthRateTransition(rate)
    df = tbl.to_frame(tbl.local_columns)

    print("%d agents before transition" % len(df.index))
    df, added, copied, removed = transition.transition(df, None)
    print("%d agents after transition" % len(df.index))

    df.loc[added, location_fname] = -1
    orca.add_table(tbl.name, df)


def _print_number_unplaced(df, fieldname):
    print("Total currently unplaced: %d" % df[fieldname].value_counts().get(-1, 0))


def random_choices(model, choosers, alternatives):
    """
    Simulate choices using random choice, weighted by probability
    but not capacity constrained.
    Parameters
    ----------
    model : SimulationChoiceModel
        Fitted model object.
    choosers : pandas.DataFrame
        DataFrame of choosers.
    alternatives : pandas.DataFrame
        DataFrame of alternatives.
    Returns
    -------
    choices : pandas.Series
        Mapping of chooser ID to alternative ID.
    """
    probabilities = model.calculate_probabilities(choosers, alternatives)
    # per-(segment, year) stream so a change in one LCM segment doesn't perturb
    # another's choices (model.name is the segment id)
    rng = step_rng("lcm_random_choice", getattr(model, "name", ""))
    choices = rng.choice(
        probabilities.index, size=len(choosers), replace=True, p=probabilities.values
    )
    return pd.Series(choices, index=choosers.index)


def unit_choices(model, choosers, alternatives):
    """
    Simulate choices using unit choice.  Alternatives table is expanded
    to be of length alternatives.vacant_variables, then choices are simulated
    from among the universe of vacant units, respecting alternative capacity.
    Parameters
    ----------
    model : SimulationChoiceModel
        Fitted model object.
    choosers : pandas.DataFrame
        DataFrame of choosers.
    alternatives : pandas.DataFrame
        DataFrame of alternatives.
    Returns
    -------
    choices : pandas.Series
        Mapping of chooser ID to alternative ID.
    """
    supply_variable, vacant_variable = model.supply_variable, model.vacant_variable

    available_units = alternatives[supply_variable]
    vacant_units = alternatives[vacant_variable]
    vacant_units = vacant_units[
        vacant_units.index.values >= 0
    ]  ## must have positive index

    print("There are %d total available units" % available_units.sum())
    print("    and %d total choosers" % len(choosers))
    print(
        "    but there are %d overfull alternatives"
        % len(vacant_units[vacant_units < 0])
    )

    vacant_units = vacant_units[vacant_units > 0]

    indexes = np.repeat(vacant_units.index.values, vacant_units.values.astype("int"))
    isin = pd.Series(indexes).isin(alternatives.index)
    missing = len(isin[isin == False])
    indexes = indexes[isin.values]
    units = alternatives.loc[indexes].reset_index()

    print("    for a total of %d temporarily empty units" % vacant_units.sum())
    print("    in %d alternatives total in the region" % len(vacant_units))

    if missing > 0:
        print("WARNING: %d indexes aren't found in the locations df -" % missing)
        print("    this is usually because of a few records that don't join ")
        print("    correctly between the locations df and the aggregations tables")

    print("There are %d total movers for this LCM" % len(choosers))

    if len(choosers) > vacant_units.sum():
        print("WARNING: Not enough locations for movers")
        print("    reducing locations to size of movers for performance gain")
        choosers = choosers.head(vacant_units.sum())

    choices = model.predict(choosers, units, debug=True)

    def identify_duplicate_choices(choices):
        choice_counts = choices.value_counts()
        return choice_counts[choice_counts > 1].index.values

    if model.choice_mode == "individual":
        print("Choice mode is individual, so utilizing lottery choices.")

        chosen_multiple_times = identify_duplicate_choices(choices)

        while len(chosen_multiple_times) > 0:
            duplicate_choices = choices[choices.isin(chosen_multiple_times)]

            # Identify the choosers who keep their choice, and those who must
            # choose again.
            keep_choice = duplicate_choices.drop_duplicates()
            rechoose = duplicate_choices[
                ~duplicate_choices.index.isin(keep_choice.index)
            ]

            # Subset choices, units, and choosers to account for occupied
            # units and choosers who need to choose again.
            choices = choices.drop(rechoose.index)
            units_remaining = units.drop(choices.values)
            choosers = choosers.drop(choices.index)

            # Agents choose again.
            next_choices = model.predict(choosers, units_remaining)
            choices = pd.concat([choices, next_choices])
            chosen_multiple_times = identify_duplicate_choices(choices)

    return pd.Series(
        units.loc[choices.values][model.choice_column].values, index=choices.index
    )


class SimulationChoiceModel(MNLDiscreteChoiceModel):
    """
    A discrete choice model with parameters needed for simulation.
    Initialize with MNLDiscreteChoiceModel's init parameters or with from_yaml, 
    then add simulation parameters with set_simulation_params().

    """

    def set_simulation_params(
        self,
        name,
        supply_variable,
        vacant_variable,
        choosers,
        alternatives,
        summary_alts_xref=None,
    ):
        """
        Add simulation parameters as additional attributes.
        Parameters
        ----------
        name : str
            Name of the model.
        supply_variable : str
            The name of the column in the alternatives table indicating number
            of available spaces, vacant or not, that can be occupied by
            choosers.
        vacant_variable : str
            The name of the column in the alternatives table indicating number
            of vacant spaces that can be occupied by choosers.
        choosers : str
            Name of the choosers table.
        alternatives : str
            Name of the alternatives table.
        summary_alts_xref : dict or pd.Series, optional
            Mapping of alternative index to summary alternative id.  For use
            in evaluating a model with many alternatives.
        Returns
        -------
        None
        """
        self.name = name
        self.supply_variable = supply_variable
        self.vacant_variable = vacant_variable
        self.choosers = choosers
        self.alternatives = alternatives
        self.summary_alts_xref = summary_alts_xref

    def simulate(self, choice_function=None, save_probabilities=False, **kwargs):
        """
        Computing choices, with arbitrary function for handling simulation strategy. 
        Parameters
        ----------
        choice_function : function
            Function defining how to simulate choices based on fitted model.
            Function must accept the following 3 arguments:  model object, choosers
            DataFrame, and alternatives DataFrame.  Additional optional keyword
            args can be utilized by function if needed (kwargs).
        save_probabilities : bool
            If true, will save the calculated probabilities underlying the simulation 
            as an orca injectable with name 'probabilities_modelname_itervar'.
        Returns
        -------
        choices : pandas.Series
            Mapping of chooser ID to alternative ID. Some choosers
            will map to a nan value when there are not enough alternatives
            for all the choosers.
        """
        choosers, alternatives = self.calculate_model_variables()

        # By convention, choosers are denoted by a -1 value in the choice column
        choosers = choosers[choosers[self.choice_column] == -1]
        print("%s agents are making a choice." % len(choosers))

        if choice_function:
            choices = choice_function(self, choosers, alternatives, **kwargs)
        else:
            choices = self.predict(choosers, alternatives, debug=True)

        if save_probabilities:
            if not self.sim_pdf:
                probabilities = self.calculate_probabilities(
                    self, choosers, alternatives
                )
            else:
                probabilities = self.sim_pdf.reset_index().set_index("alternative_id")[
                    0
                ]
            orca.add_injectable(
                "probabilities_%s_%s" % (self.name, orca.get_injectable("iter_var")),
                probabilities,
            )

        return choices

    def calculate_probabilities(self, choosers, alternatives):
        """
        Calculate model probabilities.
        Parameters
        ----------
        choosers : pandas.DataFrame
            DataFrame of choosers.
        alternatives : pandas.DataFrame
            DataFrame of alternatives.
        Returns
        -------
        probabilities : pandas.Series
            Mapping of alternative ID to probabilities.
        """
        probabilities = self.probabilities(choosers, alternatives)
        probabilities = probabilities.reset_index().set_index("alternative_id")[
            0
        ]  # remove chooser_id col from idx
        return probabilities

    def calculate_model_variables(self):
        """
        Calculate variables needed to simulate the model, and returns DataFrames 
        of simulation-ready tables with needed variables.
        Returns
        -------
        choosers : pandas.DataFrame
            DataFrame of choosers.
        alternatives : pandas.DataFrame
            DataFrame of alternatives.
        """
        columns_used = self.columns_used() + [self.choice_column]
        choosers = orca.get_table(self.choosers).to_frame(columns_used)

        supply_column_names = [
            col
            for col in [self.supply_variable, self.vacant_variable]
            if col is not None
        ]
        alternatives = orca.get_table(self.alternatives).to_frame(
            columns_used + supply_column_names
        )
        return choosers, alternatives

    def score(
        self,
        scoring_function=accuracy_score,
        choosers=None,
        alternatives=None,
        aggregate=False,
        apply_filter=True,
    ):
        """
        Calculate score for model.  Defaults to accuracy score, but other
        scoring functions can be provided.  Computed on all choosers/
        alternatives by default, but can also be computed on user-supplied
        test datasets.  If model has a summary_alts_xref, then score
        calculated after mapping to summary ids.
        Parameters
        ----------
        scoring_function : function, default sklearn.metrics.accuracy_score
            Function defining how to score model predictions. Function must
            accept the following 2 arguments:  pd.Series of observed choices,
            pd.Series of predicted choices.
        choosers : pandas.DataFrame, optional
            DataFrame of choosers.
        alternatives : pandas.DataFrame, optional
            DataFrame of alternatives.
        aggregate : bool
            Whether to calculate score based on total count of choosers that
            made each choice, rather than based on disaggregate choices.
        apply_filter : bool
            Whether to apply the model's choosers_predict_filters prior to
            calculating score.  If supplying own test dataset, and do not want
            it further manipulated, then set to False.
        Returns
        -------
        score : float
            The model's score (accuracy score by default).
        """
        if choosers is None or alternatives is None:
            choosers, alternatives = self.calculate_model_variables()

        if apply_filter:
            choosers = choosers.query(self.choosers_predict_filters)

        choosers = choosers[
            (~choosers[self.choice_column].isnull())
            | (choosers[self.choice_column] != -1)
        ]
        observed_choices = choosers[self.choice_column].astype("int")
        predicted_choices = random_choices(self, choosers, alternatives)

        if self.summary_alts_xref is not None:
            observed_choices = observed_choices.map(self.summary_alts_xref)
            predicted_choices = predicted_choices.map(self.summary_alts_xref)

        if aggregate:
            observed_choices = observed_choices.value_counts()
            predicted_choices = predicted_choices.value_counts()
        try:
            return scoring_function(observed_choices, predicted_choices)
        except:
            import pdb

            pdb.set_trace()


def apply_filter_query(df, filters=None):
    """
    Use the DataFrame.query method to filter a table down to the
    desired rows.

    Parameters
    ----------
    df : pandas.DataFrame
    filters : list of str or str, optional
        List of filters to apply. Will be joined together with
        ' and ' and passed to DataFrame.query. A string will be passed
        straight to DataFrame.query.
        If not supplied no filtering will be done.

    Returns
    -------
    filtered_df : pandas.DataFrame

    """
    if filters:
        if isinstance(filters, str):
            query = filters
        else:
            query = " and ".join(filters)
        return df.query(query)
    else:
        return df


def _filterize(name, value):
    """
    Turn a `name` and `value` into a string expression compatible
    the ``DataFrame.query`` method.

    Parameters
    ----------
    name : str
        Should be the name of a column in the table to which the
        filter will be applied.

        A suffix of '_max' will result in a "less than" filter,
        a suffix of '_min' will result in a "greater than or equal to" filter,
        and no recognized suffix will result in an "equal to" filter.
    value : any
        Value side of filter for comparison to column values.

    Returns
    -------
    filter_exp : str

    """
    if name.endswith("_min"):
        name = name[:-4]
        comp = ">="
    elif name.endswith("_max"):
        name = name[:-4]
        comp = "<"
    else:
        comp = "=="

    result = "{} {} {!r}".format(name, comp, value)
    return result


def filter_table(table, filter_series, ignore=None):
    """
    Filter a table based on a set of restrictions given in
    Series of column name / filter parameter pairs. The column
    names can have suffixes `_min` and `_max` to indicate
    "less than" and "greater than" constraints.

    Parameters
    ----------
    table : pandas.DataFrame
        Table to filter.
    filter_series : pandas.Series
        Series of column name / value pairs of filter constraints.
        Columns that ends with '_max' will be used to create
        a "less than" filters, columns that end with '_min' will be
        used to create "greater than or equal to" filters.
        A column with no suffix will be used to make an 'equal to' filter.
    ignore : sequence of str, optional
        List of column names that should not be used for filtering.

    Returns
    -------
    filtered : pandas.DataFrame

    """
    ignore = ignore if ignore else set()

    # Build the boolean mask directly instead of going through
    # apply_filter_query/DataFrame.query. These filters are always simple
    # column comparisons ('_min' -> >=, '_max' -> <, otherwise ==), so a
    # vectorized mask is result-identical to query but skips expression
    # parsing and the per-call index resolver query rebuilds every time.
    # Mirrors urbansim.models.util.filter_table.
    mask = np.ones(len(table), dtype=bool)
    for name, val in filter_series.items():
        if name in ignore or (isinstance(val, numbers.Number) and np.isnan(val)):
            continue
        if name.endswith("_min"):
            mask &= table[name[:-4]].values >= val
        elif name.endswith("_max"):
            mask &= table[name[:-4]].values < val
        else:
            mask &= table[name].values == val

    return table[mask]


def _git_output(*args):
    return subprocess.check_output(["git", *args]).decode().strip()


def _git_is_dirty():
    return bool(_git_output("status", "--porcelain"))


def _city_factors_path(config_dir):
    """The city-factor csv the run reads (models.hlcm.calibration.city_factors), not a
    fixed name: a run that names another file kept a copy of the wrong one before."""
    try:
        with open(os.path.join(config_dir, "model_structure.yaml")) as f:
            name = yaml.safe_load(f)["models"]["hlcm"]["calibration"].get("city_factors")
    except (OSError, KeyError, TypeError):
        name = None
    if not name:
        return os.path.join(config_dir, "hlcm_city_factors.csv")
    return name if os.path.isabs(name) else os.path.join(config_dir, name)


def _copy_run_configs(data_out_dir, yaml_configs):
    configs_dir = os.path.join(data_out_dir, "configs_used")
    os.makedirs(configs_dir, exist_ok=True)

    config_dir = misc.configs_dir()
    config_sources = {
        "demolition_model": os.path.join(config_dir, "demolition_model.yaml"),
        "res_developer": os.path.join(config_dir, "res_developer.yaml"),
        "nonres_developer": os.path.join(config_dir, "nonres_developer.yaml"),
        "proforma": os.path.join(config_dir, "proforma.yaml"),
        "cost_shifters": os.path.join(config_dir, "cost_shifters.yaml"),
        "developer_selection_coefs": os.path.join(
            config_dir, "developer_selection_coefs.yaml"
        ),
        "mcd_hu_sampling": os.path.join(config_dir, "mcd_hu_sampling.yaml"),
        "model_steps": os.path.join(config_dir, yaml_configs),
        "demolition_rates": os.path.join(config_dir, "demolition_rates.csv"),
        "demolition_stock_rates": os.path.join(config_dir, "demolition_stock_rates.csv"),
        "model_structure": os.path.join(config_dir, "model_structure.yaml"),
        "hlcm_city_factors": _city_factors_path(config_dir),
    }

    copied = {}
    for name, src in config_sources.items():
        if not os.path.exists(src):
            copied[name] = None
            continue
        dst = os.path.join(configs_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        copied[name] = dst
    return copied


def write_run_metadata(data_out, input_hdf_path, run_options, repm_model_type="XGBoost"):
    """Write run_config.yaml and copy key model configs into the run folder."""
    data_out_dir = orca.get_injectable("data_out_dir")
    os.makedirs(data_out_dir, exist_ok=True)

    yaml_configs = orca.get_injectable("yaml_configs")
    copied_configs = _copy_run_configs(data_out_dir, yaml_configs)
    run_config = {
        "run": {
            "run_output": data_out,
            "run_output_dir": data_out_dir,
            "base_year": orca.get_injectable("base_year"),
            "final_year": orca.get_injectable("final_year"),
            "random_seed": orca.get_injectable("random_seed"),
        },
        "code": {
            "git_branch_name": _git_output("rev-parse", "--abbrev-ref", "HEAD"),
            "git_commit_id": _git_output("rev-parse", "HEAD"),
            "git_is_dirty": _git_is_dirty(),
        },
        "inputs": {
            "input_hdf_path": input_hdf_path,
            "input_hdf_schema_snapshot": os.path.join(
                data_out_dir, "input_hdf_schema_snapshot.yaml"
            ),
            "hlcm_model_path": orca.get_injectable("hlcm_model_path"),
            "elcm_model_path": orca.get_injectable("elcm_model_path"),
            "xgb_repm_dir": orca.get_injectable("xgb_repm_dir") if orca.is_injectable("xgb_repm_dir") else "configs/repm_xgb",
        },
        "switches": {
            **run_options,
            "ENABLE_SCENARIO": orca.get_injectable("ENABLE_SCENARIO"),
            "use_checkpoint": orca.get_injectable("use_checkpoint"),
            "runnum_to_resume": orca.get_injectable("runnum_to_resume"),
            "allow_total_pop_fallback": orca.get_injectable("allow_total_pop_fallback"),
            "require_full_control_coverage": orca.get_injectable(
                "require_full_control_coverage"
            ),
        },
        "configs": {
            "yaml_configs": yaml_configs,
            "configs_used_dir": os.path.join(data_out_dir, "configs_used"),
            "copied_configs": copied_configs,
            "repm_model_type": repm_model_type,
        },
    }

    with open(os.path.join(data_out_dir, "run_config.yaml"), "w") as f:
        import yaml

        yaml.dump(run_config, f, default_flow_style=False, sort_keys=False)


def run_log(log_txt, file_path=None):
    """
    append run info to log file
    file_path: log file folder, same as indicator folder
    """
    if file_path is not None:
        data_out_dir = file_path
    elif "data_out_dir" in orca.list_injectables():
        data_out_dir = orca.get_injectable("data_out_dir")
    else:
        data_out_dir = "./"

    if not (os.path.exists(data_out_dir)):
        os.makedirs(data_out_dir)

    with open(os.path.join(data_out_dir, "run_log.txt"), "a") as logf:
        logf.write(log_txt + "\n")


def debug_log(file_path=None):
    """
    write all logging DEBUG info to file
    """
    if file_path is not None:
        data_out_dir = file_path
    elif "data_out_dir" in orca.list_injectables():
        data_out_dir = orca.get_injectable("data_out_dir")
    else:
        data_out_dir = "./"

    if not (os.path.exists(data_out_dir)):
        os.makedirs(data_out_dir)

    logging.basicConfig(
        filename=os.path.join(data_out_dir, "run_debug.txt"),
        filemode="w",
        format="%(message)s",
        level=logging.DEBUG,
        force=True,
    )


# ============================================================================
# REPM Utilities for XGBoost Integration
# ============================================================================

# Building type aggregation mapping (must match variables_building.py)
XGB_AGGREGATION_MAPPING = {
    13: 11, 14: 11, 92: 11, 93: 11,  # Institutional -> 11
    42: 41, 95: 41,                    # TCU -> 41
    52: 51, 53: 51,                    # Medical -> 51
    63: 61, 65: 61, 91: 61,            # Entertainment+Hospitality -> 61
}
XGB_ALL_BUILDING_BTYPES = [11, 32, 41, 51, 61, 71, 84, 94]

# Store XGBoost predictions for comparison
_xgb_predictions = {'res': {}, 'nonres': {}}

# Cache for buildings features - load ALL features once per year
_xgb_features_cache = {'year': None, 'df': None, 'all_features': None}

# Retired from REPM because bike mode share is too small for these to be
# defensible regional price indicators. New estimates exclude them; zeros keep
# pre-existing artifacts usable until they are retrained.
RETIRED_REPM_FEATURES = {
    'bike_nearest_grocery',
    'bike_nearest_library',
    'bike_nearest_park',
}


def get_all_xgb_features():
    """Get union of all features used by any XGBoost model."""
    import joblib
    from repm.city_effects import city_id_from_feature

    model_dir = orca.get_injectable("xgb_repm_dir") if orca.is_injectable("xgb_repm_dir") else "configs/repm_xgb"
    all_features = set()

    if not os.path.exists(model_dir):
        return all_features

    for model_name in os.listdir(model_dir):
        metadata_path = os.path.join(model_dir, model_name, "metadata.pkl")
        if os.path.isdir(os.path.join(model_dir, model_name)) and os.path.exists(metadata_path):
            meta = joblib.load(metadata_path)
            all_features.update(meta['feature_names'])

    all_features.difference_update(RETIRED_REPM_FEATURES)
    # City fixed effects are reconstructed from city_id by models.py rather
    # than requested as physical building-table columns.
    all_features = {
        feature for feature in all_features
        if city_id_from_feature(feature) is None
    }
    return all_features


def get_cached_buildings_df(buildings, needed_cols, year):
    """
    Get buildings dataframe with caching.

    Strategy: Load ALL features once per year, then subset for each model.
    This avoids 64 separate to_frame() calls with different column lists.
    """
    global _xgb_features_cache

    # If year changed, invalidate cache
    if _xgb_features_cache['year'] != year:
        _xgb_features_cache['year'] = year
        _xgb_features_cache['df'] = None

    # Load all features if not cached
    if _xgb_features_cache['df'] is None:
        # Get all unique features across all models
        all_features = get_all_xgb_features()

        # Also add filter columns
        filter_cols = {'hedonic_id', 'residential_units', 'non_residential_sqft',
                      'sqft_price_res', 'sqft_price_nonres', 'city_id'}
        all_features.update(filter_cols)

        print(f"  Loading {len(all_features)} features for caching...")
        _xgb_features_cache['df'] = buildings.to_frame(list(all_features))
        _xgb_features_cache['all_features'] = all_features
        print(f"  Cached buildings df: {len(_xgb_features_cache['df'])} rows")

    # Return subset of cached dataframe
    df = _xgb_features_cache['df']

    # Check for missing features and fill with 0
    missing = set(needed_cols) - set(df.columns)
    if missing:
        for feat in missing:
            df[feat] = 0

    return df[list(needed_cols)] if needed_cols else df


def get_xgb_predictions():
    """Get the stored XGBoost predictions for comparison."""
    return _xgb_predictions


def add_xgb_prediction(pred_key, hedonic_id, predictions, model_name, r2):
    """Add an XGBoost prediction to the storage."""
    global _xgb_predictions
    _xgb_predictions[pred_key][hedonic_id] = {
        'predictions': predictions,
        'model_name': model_name,
        'r2': r2
    }


def simulate_lasso_prices():
    """
    Run Lasso REPM predictions without updating building prices.
    Returns dict of predictions by hedonic_id for comparison.
    """
    lasso_predictions = {'res': {}, 'nonres': {}}

    repm_dir = os.path.join(misc.models_dir(), "repm_2050")
    if not os.path.exists(repm_dir):
        return lasso_predictions

    buildings = orca.get_table("buildings")
    nodes_walk = orca.get_table("nodes_walk")

    for repm_config in sorted(os.listdir(repm_dir)):
        if not repm_config.endswith('.yaml'):
            continue

        model_name = repm_config.split(".")[0]
        yaml_file = "repm_2050/" + repm_config

        if repm_config.startswith("res"):
            pred_key = 'res'
        elif repm_config.startswith("nonres"):
            pred_key = 'nonres'
        else:
            continue

        try:
            import yaml
            import re

            cfg = misc.config(yaml_file)
            cfg_data = yaml.load(open(cfg), Loader=yaml.FullLoader)

            # Get hedonic_id from predict_filters
            predict_filters = cfg_data.get('predict_filters', '')
            hid = None
            if 'hedonic_id' in predict_filters:
                match = re.search(r'hedonic_id\s*==\s*(\d+)', predict_filters)
                if match:
                    hid = int(match.group(1))

            # Run prediction without updating
            df = to_frame([buildings, nodes_walk], cfg)
            df = deal_with_nas(df)
            price_or_rent, _ = yaml_to_class(cfg).predict_from_cfg(df, cfg)

            # Clamp values (same as XGBoost)
            price_or_rent = price_or_rent.clip(lower=1, upper=700)

            if hid is not None:
                lasso_predictions[pred_key][hid] = {
                    'predictions': price_or_rent,
                    'model_name': model_name
                }

        except Exception as e:
            pass  # Skip failed models silently

    return lasso_predictions


def get_lasso_r2(yaml_file):
    """Get R² value from Lasso YAML config file."""
    import yaml
    try:
        cfg_path = misc.config(yaml_file)
        with open(cfg_path, 'r') as f:
            cfg_data = yaml.load(f, Loader=yaml.FullLoader)
        return cfg_data.get('fit_rsquared', None)
    except:
        return None


def repm_comparison_log():
    """
    Compare XGBoost vs Lasso predictions and log results.
    Should be called as an orca step after all REPM steps complete.
    """
    from datetime import datetime

    global _xgb_predictions

    # Get year with proper fallback
    year = orca.get_injectable("year") if orca.is_injectable("year") else None
    if year is None:
        return

    print("\n" + "=" * 80)
    print(f"REPM COMPARISON: XGBoost vs Lasso - Year {year}")
    print("=" * 80)

    # Run Lasso predictions for comparison
    print("  Running Lasso predictions for comparison...")
    lasso_predictions = simulate_lasso_prices()

    # Prepare log content
    log_lines = []
    log_lines.append("=" * 80)
    log_lines.append(f"REPM Model Comparison - Year {year}")
    log_lines.append(f"Generated: {datetime.now().isoformat()}")
    log_lines.append("=" * 80)

    comparison_summary = {
        'residential': {'count': 0, 'correlations': [], 'xgb_means': [], 'lasso_means': []},
        'non_residential': {'count': 0, 'correlations': [], 'xgb_means': [], 'lasso_means': []}
    }

    # Compare residential
    print("\n[Residential Comparison]")
    log_lines.append("\n## Residential Prices ##")
    print(f"  {'hedonic_id':<12} {'n':>10} {'Lasso $':>10} {'XGB $':>10} {'Diff $':>8} {'Diff %':>7} {'r(Lasso)':>9} {'r(XGB)':>8}")
    print(f"  {'-'*80}")
    log_lines.append(f"  {'hedonic_id':<12} {'n':>10} {'Lasso_mean':>10} {'XGB_mean':>10} {'Diff_$':>8} {'Diff_%':>7} {'R2_Lasso':>9} {'R2_XGB':>8}")

    res_hids = set(_xgb_predictions['res'].keys()) & set(lasso_predictions['res'].keys())
    for hid in sorted(res_hids):
        xgb_data = _xgb_predictions['res'][hid]
        lasso_data = lasso_predictions['res'][hid]
        xgb_pred = xgb_data['predictions']
        lasso_pred = lasso_data['predictions']

        common_idx = xgb_pred.index.intersection(lasso_pred.index)
        if len(common_idx) < 10:
            continue

        xgb_vals = xgb_pred.loc[common_idx]
        lasso_vals = lasso_pred.loc[common_idx]

        xgb_mean = xgb_vals.mean()
        lasso_mean = lasso_vals.mean()
        mean_diff = xgb_mean - lasso_mean
        pct_diff = (mean_diff / lasso_mean * 100)
        corr = xgb_vals.corr(lasso_vals)

        # Get R² values
        xgb_r2 = xgb_data.get('r2', None)
        lasso_r2 = get_lasso_r2(f"repm_2050/res_repm{hid}.yaml")

        comparison_summary['residential']['count'] += len(common_idx)
        comparison_summary['residential']['correlations'].append(corr)
        comparison_summary['residential']['xgb_means'].append(xgb_mean)
        comparison_summary['residential']['lasso_means'].append(lasso_mean)

        xgb_r2_str = f"{xgb_r2:.4f}" if xgb_r2 is not None else "N/A"
        lasso_r2_str = f"{lasso_r2:.4f}" if lasso_r2 is not None else "N/A"

        line = f"  {hid:<12} {len(common_idx):>10,} ${lasso_mean:>8.2f} ${xgb_mean:>8.2f} ${mean_diff:>+6.2f} {pct_diff:>+5.1f}% {lasso_r2_str:>9} {xgb_r2_str:>8}"
        print(line)
        log_lines.append(f"  {hid:<12} {len(common_idx):>10,} ${lasso_mean:>8.2f} ${xgb_mean:>8.2f} ${mean_diff:>+6.2f} {pct_diff:>+5.1f}% {lasso_r2_str:>9} {xgb_r2_str:>8}")

    # Compare non-residential
    print("\n[Non-Residential Comparison]")
    log_lines.append("\n## Non-Residential Prices ##")
    print(f"  {'hedonic_id':<12} {'n':>10} {'Lasso $':>10} {'XGB $':>10} {'Diff $':>8} {'Diff %':>7} {'r(Lasso)':>9} {'r(XGB)':>8}")
    print(f"  {'-'*80}")
    log_lines.append(f"  {'hedonic_id':<12} {'n':>10} {'Lasso_mean':>10} {'XGB_mean':>10} {'Diff_$':>8} {'Diff_%':>7} {'R2_Lasso':>9} {'R2_XGB':>8}")

    nonres_hids = set(_xgb_predictions['nonres'].keys()) & set(lasso_predictions['nonres'].keys())
    for hid in sorted(nonres_hids):
        xgb_data = _xgb_predictions['nonres'][hid]
        lasso_data = lasso_predictions['nonres'][hid]
        xgb_pred = xgb_data['predictions']
        lasso_pred = lasso_data['predictions']

        common_idx = xgb_pred.index.intersection(lasso_pred.index)
        if len(common_idx) < 10:
            continue

        xgb_vals = xgb_pred.loc[common_idx]
        lasso_vals = lasso_pred.loc[common_idx]

        xgb_mean = xgb_vals.mean()
        lasso_mean = lasso_vals.mean()
        mean_diff = xgb_mean - lasso_mean
        pct_diff = (mean_diff / lasso_mean * 100)
        corr = xgb_vals.corr(lasso_vals)

        # Get R² values
        xgb_r2 = xgb_data.get('r2', None)
        lasso_r2 = get_lasso_r2(f"repm_2050/nonres_repm{hid}.yaml")

        comparison_summary['non_residential']['count'] += len(common_idx)
        comparison_summary['non_residential']['correlations'].append(corr)
        comparison_summary['non_residential']['xgb_means'].append(xgb_mean)
        comparison_summary['non_residential']['lasso_means'].append(lasso_mean)

        xgb_r2_str = f"{xgb_r2:.4f}" if xgb_r2 is not None else "N/A"
        lasso_r2_str = f"{lasso_r2:.4f}" if lasso_r2 is not None else "N/A"

        line = f"  {hid:<12} {len(common_idx):>10,} ${lasso_mean:>8.2f} ${xgb_mean:>8.2f} ${mean_diff:>+6.2f} {pct_diff:>+5.1f}% {lasso_r2_str:>9} {xgb_r2_str:>8}"
        print(line)
        log_lines.append(f"  {hid:<12} {len(common_idx):>10,} ${lasso_mean:>8.2f} ${xgb_mean:>8.2f} ${mean_diff:>+6.2f} {pct_diff:>+5.1f}% {lasso_r2_str:>9} {xgb_r2_str:>8}")

    # Summary statistics
    print("\n[Summary]")
    print(f"  {'-'*80}")
    log_lines.append("\n## Summary ##")

    if comparison_summary['residential']['correlations']:
        res_avg_corr = np.mean(comparison_summary['residential']['correlations'])
        res_avg_xgb = np.mean(comparison_summary['residential']['xgb_means'])
        res_avg_lasso = np.mean(comparison_summary['residential']['lasso_means'])
        res_count = comparison_summary['residential']['count']
        res_diff = res_avg_xgb - res_avg_lasso
        res_pct = (res_diff / res_avg_lasso * 100)
        print(f"  Residential: {res_count:,} buildings")
        print(f"    Lasso avg: ${res_avg_lasso:.2f}, XGB avg: ${res_avg_xgb:.2f}, Diff: ${res_diff:+.2f} ({res_pct:+.1f}%)")
        print(f"    Avg correlation: {res_avg_corr:.3f}")
        log_lines.append(f"Residential: {res_count:,} buildings")
        log_lines.append(f"  Lasso avg: ${res_avg_lasso:.2f}, XGB avg: ${res_avg_xgb:.2f}, Diff: ${res_diff:+.2f} ({res_pct:+.1f}%)")
        log_lines.append(f"  Avg correlation: {res_avg_corr:.3f}")

    if comparison_summary['non_residential']['correlations']:
        nonres_avg_corr = np.mean(comparison_summary['non_residential']['correlations'])
        nonres_avg_xgb = np.mean(comparison_summary['non_residential']['xgb_means'])
        nonres_avg_lasso = np.mean(comparison_summary['non_residential']['lasso_means'])
        nonres_count = comparison_summary['non_residential']['count']
        nonres_diff = nonres_avg_xgb - nonres_avg_lasso
        nonres_pct = (nonres_diff / nonres_avg_lasso * 100)
        print(f"  Non-residential: {nonres_count:,} buildings")
        print(f"    Lasso avg: ${nonres_avg_lasso:.2f}, XGB avg: ${nonres_avg_xgb:.2f}, Diff: ${nonres_diff:+.2f} ({nonres_pct:+.1f}%)")
        print(f"    Avg correlation: {nonres_avg_corr:.3f}")
        log_lines.append(f"Non-residential: {nonres_count:,} buildings")
        log_lines.append(f"  Lasso avg: ${nonres_avg_lasso:.2f}, XGB avg: ${nonres_avg_xgb:.2f}, Diff: ${nonres_diff:+.2f} ({nonres_pct:+.1f}%)")
        log_lines.append(f"  Avg correlation: {nonres_avg_corr:.3f}")

    print("=" * 80)
    log_lines.append("=" * 80)

    # Write log to file
    log_dir = "runs/simulate_logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"repm_comparison_{year}.log")

    with open(log_file, 'w') as f:
        f.write('\n'.join(log_lines))

    print(f"\n  Comparison log saved to: {log_file}")


def log_res_developer_year(year, reg_7yr, reg_dev, la_hist_rate, la_dev, la_events, nb, run_name):
    # total = developer + events/refiner; ratio vs 2014-2020 historical baseline
    las = sorted(set(la_hist_rate.index) | set(la_dev.index) | set(la_events.index))
    la_rows = "\n".join(
        "  {:<6} {:>10,.0f} {:>8,} {:>8,} {:>8,}  {:.2f}x".format(
            la,
            float(la_hist_rate.get(la, 0)),
            int(la_events.get(la, 0) or 0),
            int(la_dev.get(la, 0) or 0),
            int(la_events.get(la, 0) or 0) + int(la_dev.get(la, 0) or 0),
            (int(la_events.get(la, 0) or 0) + int(la_dev.get(la, 0) or 0)) / max(float(la_hist_rate.get(la, 0)), 1),
        )
        for la in las
    )
    reg_events = int(la_events.sum()) if len(la_events) else 0
    reg_total  = reg_dev + reg_events
    reg_base   = float(la_hist_rate.sum()) if len(la_hist_rate) else max(reg_7yr, 1)
    bt = (nb.groupby(["large_area_id", "building_type_id"])["residential_units"]
            .sum().unstack(fill_value=0).to_string()) if len(nb) else "  (none)"
    log_dir  = os.path.join("runs", "simulate_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"res_developer_{run_name}.log")
    with open(log_path, "a") as _f:
        _f.write(
            f"=== Residential Developer | year {year} ===\n"
            f"  region: base_rate={reg_base:,.0f}  events={reg_events:,}  dev={reg_dev:,}"
            f"  total={reg_total:,}  ratio={reg_total/reg_base:.2f}x\n"
            f"  {'LA':<6} {'base_rate':>10} {'events':>8} {'dev':>8} {'total':>8}  ratio\n"
            f"{la_rows}\n"
            f"  btype×LA:\n{bt}\n\n"
        )
    print(f"  res_developer log → {log_path}")


# ---------------------------------------------------------------------------
# City HH + HH pop rebalance (orca step hh_pop_rebalance in models.py): each year, after HLCM,
# move a few whole households between target units of the same large area toward the unit
# HH and HH pop targets.
#   shift: a household to a vacant unit of another target unit (HH gap left by the HLCM feedback)
#   swap:  two households of the same segment and housing class trade buildings (pop gap)
# No household is created or edited; large-area HH and HH pop do not change.
# On/off: HH_POP_REBALANCE in simulation_2055.py; target files: input_paths.py; settings:
# models.hlcm.calibration.city_pop_rebalance. Plan: .claude/plans/HH_POP_REBALANCE_PLAN.md.
# Entry point outside the simulation (DataFrames or orca tables, one year, read only):
# rebalance_city_households.
# ---------------------------------------------------------------------------
_CITY_POP_T = {}  # loaded targets, by (hh path, pop path); read once per run


def targets_yearly(df):
    """t<year> columns -> float frame unit x every year, linear between the given years."""
    # target years present in the file (t2025, t2030, ... -> 2025, 2030, ...)
    yc = sorted(int(c[1:]) for c in df.columns if c[:1] == 't' and c[1:].isdigit())
    # those columns as floats, named by year
    t = df[['t%d' % y for y in yc]].astype(float)
    t.columns = yc
    # add the missing years and fill them on a straight line between the given years
    t = t.reindex(columns=range(yc[0], yc[-1] + 1)).interpolate(axis=1)
    t.attrs["given"] = yc  # years in the file (not filled)
    return t


def read_city_targets(path, cities=None):
    """Read a city target file (HH, HH pop or jobs) once, for a run to keep in memory. Job
    targets in the review layout are converted to the job target layout (needs cities: index
    city_id; large_area_id, city_name)."""
    if not os.path.exists(path):
        raise FileNotFoundError("city targets: %s not found" % path)
    t = pd.read_csv(path)
    if "city_id" not in t.columns and "jobs_target_outside_home" in t.columns:  # review layout
        if cities is None:
            raise ValueError("city job targets: review layout needs the cities table")
        t = city_job_targets_from_review(t, cities)
    return t


def _city_target_frame(t):
    """A target table (file path or DataFrame; city_id, unit_id, t<year>) indexed by city_id."""
    # path: read it; frame: city_id as a column or already the index
    t = pd.read_csv(t) if isinstance(t, (str, os.PathLike)) else t
    return t.set_index('city_id') if 'city_id' in t.columns else t


def load_city_targets(targets, keys=()):
    """(city -> unit, targets [unit (+ keys) x every year]). targets: file path or DataFrame, one
    row per city (and key): city_id, unit_id, keys..., t<year>; the cities of a unit repeat its
    target; no unit_id = one unit per city (unit_id = city_id). keys: extra target columns (e.g.
    sector_id, home_based_status). Other columns (e.g. large_area_id) are ignored."""
    t = _city_target_frame(targets)
    keys = list(keys)
    if "unit_id" not in t.columns:  # no unit_id: every city is its own unit
        t = t.assign(unit_id=t.index.to_numpy())
    # city -> unit: one unit per city
    cu = t['unit_id'].groupby(level=0).first()
    if (t['unit_id'] != cu.reindex(t.index)).any():
        raise ValueError('city targets: a city in more than one unit')
    # one target row per unit (and key), filled to every year
    T = targets_yearly(t.groupby(['unit_id'] + keys).first())
    return cu, T


def load_city_pop_targets(hh_targets, pop_targets):
    """(city -> unit, HH unit x year, HH pop unit x year). hh_targets / pop_targets: file paths
    (cached per path pair) or DataFrames, one row per city (city_id, unit_id, t<year>)."""
    paths = all(isinstance(t, (str, os.PathLike)) for t in (hh_targets, pop_targets))
    k = (str(hh_targets), str(pop_targets))
    if not paths or k not in _CITY_POP_T:
        # city -> unit comes from the HH table; the pop table must group cities the same way
        cu, H = load_city_targets(hh_targets)
        cp, P = load_city_targets(pop_targets)
        bad = cp.ne(cu.reindex(cp.index))
        if bad.any() or set(cp) != set(cu):
            raise ValueError('city pop targets: HH and pop targets differ in city -> unit (%d cities)%s'
                             % (int(bad.sum()), ': %s, %s' % k if paths else ''))
        P = P.reindex(H.index)  # pop rows in the HH table's unit order
        if not paths:  # frames: not cached (they may change between calls)
            return cu, H, P
        _CITY_POP_T[k] = (cu, H, P)
    return _CITY_POP_T[k]


def scale_targets_to_controls(t, grp, c, tol):
    """Scale the targets of each control group (a large area, or large area x sector x ...) to
    its control when their sum is off by more than tol (share). t: targets; grp: group of each
    target (same index); c: control by group. Returns (t, rows); rows: (group, target, control,
    gap, scaled) per group; a group missing on either side counts as off."""
    t = t.astype(float).copy()
    s = t.groupby(grp).sum()  # targets summed by group
    rows, fac = [], {}
    for g in sorted(set(s.index) | set(c.index)):
        # gap of the group's target sum to its control
        ts, cs = float(s.get(g, 0.0)), float(c.get(g, np.nan))
        gap = (ts - cs) / cs if cs else np.nan
        off = not np.isfinite(gap) or abs(gap) > tol
        # off: every target of the group times control / sum (shares within it kept)
        if off and ts > 0 and np.isfinite(cs):
            fac[g] = cs / ts
        rows.append((g, ts, cs, gap, off))
    if fac:
        t *= np.array([fac.get(g, 1.0) for g in grp])
    return t, rows


def check_city_pop_targets(th, tp, unit_la, c_hh, c_pop, tol):
    """Scale the unit targets of a large area to its controls when the sum is off by more
    than tol. th, tp: unit targets; unit_la: unit -> LA; c_hh, c_pop: LA controls (None = that
    kind is not checked). Returns (th, tp, rows); rows: one per LA and kind with target, control,
    gap, scaled."""
    th, tp = th.astype(float).copy(), tp.astype(float).copy()
    rows = []
    # same check for HH targets vs HH control and pop targets vs HH pop control
    out = {}
    for kind, t, c in (('hh', th, c_hh), ('hh_pop', tp, c_pop)):
        if c is None:  # no control given: not checked
            out[kind] = t
            continue
        out[kind], r = scale_targets_to_controls(t, unit_la.reindex(t.index), c, tol)
        rows += [(x[0], kind) + x[1:] for x in r]
    return out['hh'], out['hh_pop'], pd.DataFrame(rows, columns=['large_area_id', 'kind', 'target',
                                                                 'control', 'gap', 'scaled'])


def _rebalance_gap(t, x, band=0.0):
    """Whole households / persons to move into (+) or out of (-) each unit this year. The
    full gap: the yearly targets, filled in from the 5-year ones, already spread the change."""
    # gap = target - current
    g = t - x
    # inside +-band (a count, not a share): 0 (left alone); else the whole gap, rounded
    return np.rint(np.where(np.abs(g) <= band, 0.0, g)).astype(np.int64)


def _rebalance_flows(give, take):
    """North-west corner: pairs (i, j, n) moving give[i] to take[j], largest first."""
    # senders and receivers with something to move, largest amount first
    gi = [i for i in np.argsort(-give, kind='stable') if give[i] > 0]
    tj = [j for j in np.argsort(-take, kind='stable') if take[j] > 0]
    g, t = give.astype(np.int64).copy(), take.astype(np.int64).copy()  # amounts still open
    # walk both lists: match the current sender with the current receiver for as much as
    # both still have, then go to the next sender and / or receiver that is used up
    out, a, b = [], 0, 0
    while a < len(gi) and b < len(tj):
        i, j = gi[a], tj[b]
        n = min(g[i], t[j])
        out.append((i, j, int(n)))
        g[i] -= n
        t[j] -= n
        a += g[i] == 0
        b += t[j] == 0
    return out


def _band_flows(t, x, band):
    """Flows (i, j, n) for units with a gap beyond +-band. A unit beyond the band trades with any
    unit whose gap goes the other way, also one inside the band, so a lone unit off target in its
    large area still gets closed; two units inside the band never trade."""
    # whole gap of every unit; beyond the band or not
    r = np.rint(t - x).astype(np.int64)
    s = np.abs(t - x) > band
    give, take = np.maximum(-r, 0), np.maximum(r, 0)
    # senders beyond the band, to any receiver (largest first, so those beyond the band come first)
    f1 = _rebalance_flows(np.where(s, give, 0), take)
    for i, j, n in f1:
        give[i] -= n
        take[j] -= n
    # receivers beyond the band still open, from any sender left
    return f1 + _rebalance_flows(give, np.where(s, take, 0))


def hh_pop_rebalance(hb, hp, hs, hok, bu, bc, bres, bok, ula, th, tp, tol=10, rng=None):
    """One year's shifts, swaps and pop shifts, all numpy. Targets are first scaled to the placed
    LA totals. HH pop comes first: HH gaps are closed in full when they can be, the pop gap down
    to +-tol persons, even at the cost of the HH match.
    Few households placed by HLCM get involved: shifts pick sizes that also help the pop gap;
    swaps use households already moved this year (shifted or swapped) first, then the rest,
    and take the largest size difference first.

    Households (one entry per household, households table order):
      hb   int: row position of the household's building in the building arrays below
           (not the building_id); -1 = unplaced, never moved
      hp   int: persons in the household (its HH pop)
      hs   int: segment, income tercile x has seniors (income_tercile * 2 + with_seniors);
           a swap pairs two households of the same segment
      hok  bool: may be moved (sp_filter >= 0); False = left where it is
    Buildings (one entry per building, buildings table order):
      bu   int: target unit position (index into ula / th / tp) of the building's city;
           -1 = city in no target unit, its households are never moved
      bc   int: housing class, 0 = single-family (81), 1 = multi-family, -1 = mobile home (84):
           swaps are SF-SF or MF-MF; a shift puts an SF household in SF or MF, an MF household
           in MF only; mobile-home households never move and mobile homes take no one
      bres int: residential units (capacity for shifted households)
      bok  bool: may receive a shifted household (residential, hu_filter 0, sp_filter >= 0)
    Target units (one entry per unit, same order in all three):
      ula  int: large area of the unit; households move only between units of one LA
      th   float: HH target of the unit this year
      tp   float: HH pop target of the unit this year
    Settings:
      tol        HH pop gap of +-tol persons or less counts as 0 (no moves); HH gaps have no band
      rng        numpy Generator (utils.get_rng); None = unseeded
    Returns (new hb, per-unit log frame: targets, HH and pop before / after, shifts, swaps,
    pop shifts)."""
    rng = rng or np.random.default_rng()
    U = len(ula)  # number of target units
    hb = hb.copy()  # household building position, updated as households move
    hc = np.where(hb >= 0, bc[np.maximum(hb, 0)], -1)  # household class; -1 unplaced / mobile home
    hok = hok & (hc >= 0)  # movable: not unplaced, not in a mobile home
    hu = np.where(hb >= 0, bu[np.maximum(hb, 0)], -1)  # household unit; -1 none
    on = hu >= 0  # households in a target unit
    H0 = np.bincount(hu[on], minlength=U).astype(float)  # HH by unit, before
    P0 = np.bincount(hu[on], weights=hp[on], minlength=U)  # pop by unit, before
    th, tp = np.asarray(th, float).copy(), np.asarray(tp, float).copy()
    for la in np.unique(ula):  # scale targets to the placed LA totals
        m = ula == la
        th[m] *= H0[m].sum() / th[m].sum() if th[m].sum() else 0
        tp[m] *= P0[m].sum() / tp[m].sum() if tp[m].sum() else 0
    sh_out, sh_in, sw = np.zeros(U, np.int64), np.zeros(U, np.int64), np.zeros(U, np.int64)  # log counts
    ps_out, ps_in = np.zeros(U, np.int64), np.zeros(U, np.int64)  # pop shift log counts
    touched = np.zeros(len(hb), bool)  # moved this year (shift or swap)

    # shift: HH gap into vacant units
    occ = np.bincount(hb[hb >= 0], minlength=len(bu))  # households by building
    bok = bok & (bc >= 0)  # no mobile homes
    free = np.where(bok & (bu >= 0), np.maximum(bres - occ, 0), 0)  # vacant units by building
    vac = np.bincount(bu[bu >= 0], weights=free[bu >= 0], minlength=U)  # vacant units by unit
    room = vac.astype(np.int64)  # vacant units a unit can take
    gh = _rebalance_gap(th, H0)  # HH to add (+) / remove (-) this year, no band
    gp0 = _rebalance_gap(tp, P0, tol)  # persons to add / remove, to pick shift sizes
    for la in np.unique(ula):  # moves stay inside a large area
        m = np.flatnonzero(ula == la)  # units of the LA
        give = np.maximum(-gh[m], 0)  # surplus units: HH to send
        take = np.minimum(np.maximum(gh[m], 0), room[m])  # deficit units: HH to take, up to the room
        for a, b, n in _rebalance_flows(give, take):  # n households from unit i to unit j
            i, j = m[a], m[b]
            bj = np.flatnonzero((bu == j) & (free > 0))  # receiving buildings with vacancy
            slots = rng.permutation(np.repeat(bj, free[bj]))[:n]  # n random vacant units in j
            src = rng.permutation(np.flatnonzero((hu == i) & hok & ~touched))  # candidates in i, random order
            # sizes that also help the pop gap: largest first when pop should go i -> j too,
            # smallest first when it should go j -> i, else random (fewer swaps needed later)
            if gp0[i] < 0 < gp0[j]:
                src = src[np.argsort(-hp[src], kind='stable')]
            elif gp0[j] < 0 < gp0[i]:
                src = src[np.argsort(hp[src], kind='stable')]
            k = 0  # households shifted in this flow
            for c in (0, 1):  # SF slots take SF households; MF slots take MF or SF
                s = slots[bc[slots] == c]  # slots of class c
                h = src[(hc[src] <= c) & ~touched[src]][:len(s)]  # households allowed into class c
                hb[h], hu[h], hc[h] = s[:len(h)], j, c  # move
                touched[h] = True
                np.subtract.at(free, s[:len(h)], 1)  # slot taken
                k += len(h)
            sh_out[i] += k
            sh_in[j] += k

    # swap: pop gap, same segment and housing class (SF-SF, MF-MF), HH counts unchanged.
    # Households already moved this year (shifted or swapped) are used first, so the fewest
    # households placed by HLCM get pulled in.
    P1 = np.bincount(hu[on], weights=hp[on], minlength=U)  # pop by unit after shifts
    key = hs.astype(np.int64) * 8 + hc  # swap cell: segment x class
    for la in np.unique(ula):  # swaps stay inside a large area
        m = np.flatnonzero(ula == la)
        for a, b, n in _band_flows(tp[m], P1[m], tol):  # n persons i -> j
            i, j = m[a], m[b]

            # candidate pools: movable households in i (give the larger one) and j (the smaller)
            A = rng.permutation(np.flatnonzero((hu == i) & hok))
            B = rng.permutation(np.flatnonzero((hu == j) & hok))

            # group by (side, already moved this year, cell, persons)
            cell = {}
            for g, X in (('a', A), ('b', B)):
                for idx in X:
                    cell.setdefault((g, bool(touched[idx]), key[idx], hp[idx]), []).append(idx)
            rem = n  # persons still to move
            dmax = int(hp[A].max() - hp[B].min()) if len(A) and len(B) else 0

            # pairing order, cheapest first: households newly pulled in per person moved
            # (new / d; new = 0 when both already moved this year, 1 when one did, 2 when neither);
            # on a tie, more already-moved households first, then the larger size difference
            order = sorted(((2 - ta - tb) / d, -(ta + tb), -d, ta, tb, d)
                           for ta in (True, False) for tb in (True, False) for d in range(1, dmax + 1))
            for *_, ta, tb, d in order:
                if rem < d:
                    continue
                # j cells of this kind (already moved or not), in random order
                jc = sorted({(k_, s_) for g, t_, k_, s_ in cell if g == 'b' and t_ == tb},
                            key=lambda _: rng.random())
                for kk, s in jc:
                    # pair: i household of size s+d with j household of size s, same cell
                    ca, cb = cell.get(('a', ta, kk, s + d), []), cell[('b', tb, kk, s)]
                    q = min(len(ca), len(cb), rem // d)  # swaps: pairs available, no overshoot
                    if q <= 0:
                        continue

                    # trade buildings; pairs leave this flow's pools
                    x, y = np.array(ca[-q:]), np.array(cb[-q:])
                    del ca[-q:], cb[-q:]
                    hb[x], hb[y] = hb[y], hb[x].copy()
                    hu[x], hu[y] = j, i
                    touched[x] = touched[y] = True  # moved: preferred in later flows
                    sw[i] += q
                    sw[j] += q
                    rem -= q * d  # d persons moved per swap
            del cell

    # pop shift: HH pop first. Pop gap still beyond +-tol after the swaps (no same-segment,
    # same-class pair left) is closed by one-way moves into vacant units, which gives up the
    # HH match of both units. Per flow, households already moved this year go first (no new
    # household pulled in), then the largest that still fit the persons left (fewest households).
    P1 = np.bincount(hu[on], weights=hp[on], minlength=U)  # pop by unit after swaps
    for la in np.unique(ula):
        m = np.flatnonzero(ula == la)
        for a, b, n in _band_flows(tp[m], P1[m], tol):  # n persons still i -> j
            i, j = m[a], m[b]
            # vacant units in j by class, random order
            bj = np.flatnonzero((bu == j) & (free > 0))
            sl = rng.permutation(np.repeat(bj, free[bj]))
            sl = {0: list(sl[bc[sl] == 0]), 1: list(sl[bc[sl] == 1])}
            # candidates in i: already moved first, then larger first; none above n persons
            src = np.flatnonzero((hu == i) & hok & (hp <= n) & (hp > 0))
            src = src[np.lexsort((rng.random(len(src)), -hp[src], ~touched[src]))]
            rem = n  # persons still to move
            for h in src:
                if hp[h] > rem:
                    continue
                # SF household: SF unit, else MF; MF household: MF unit only
                c = next((c for c in ((0, 1) if hc[h] == 0 else (1,)) if sl[c]), None)
                if c is None:
                    continue
                s_ = sl[c].pop()
                hb[h], hu[h], hc[h], touched[h] = s_, j, c, True  # move
                free[s_] -= 1
                ps_out[i] += 1
                ps_in[j] += 1
                rem -= hp[h]
                if rem == 0 or not (sl[0] or sl[1]):
                    break

    # guards and log
    H1 = np.bincount(hu[on], minlength=U).astype(float)  # HH by unit, after
    P2 = np.bincount(hu[on], weights=hp[on], minlength=U)  # pop by unit, after
    for la in np.unique(ula):  # LA totals must not change
        m = ula == la
        if H1[m].sum() != H0[m].sum() or P2[m].sum() != P0[m].sum():
            raise AssertionError('hh_pop_rebalance changed large area %s totals' % la)
    occ1 = np.bincount(hb[hb >= 0], minlength=len(bu))  # households by building, after
    if (occ1 > np.maximum(bres, occ)).any():  # no building above its units (or its old count)
        raise AssertionError('hh_pop_rebalance overfilled %d buildings' % int((occ1 > np.maximum(bres, occ)).sum()))
    log = pd.DataFrame({'large_area_id': ula, 'target_hh': th, 'hh_before': H0, 'hh_after': H1,
                        'target_pop': tp, 'pop_before': P0, 'pop_after': P2,
                        'shift_out': sh_out, 'shift_in': sh_in, 'swaps': sw,
                        'pop_shift_out': ps_out, 'pop_shift_in': ps_in})
    return hb, log


def _table_cols(t, cols, opt=()):
    """Columns of a DataFrame or an orca table (anything with .to_frame) as a DataFrame.
    opt: optional columns, taken when present."""
    if isinstance(t, pd.DataFrame):
        miss = [c for c in cols if c not in t.columns]
        if miss:
            raise KeyError('city pop rebalance: missing columns %s' % miss)
        return t[list(cols) + [c for c in opt if c in t.columns]]
    # orca table: optional columns only when the table has them
    have = set(t.columns)
    return t.to_frame(list(cols) + [c for c in opt if c in have])


def _unit_la(b, cu, units, drop_empty=False):
    """unit -> large area: from the buildings of its cities (b: city_id, large_area_id), else
    the unit_id prefix (3 of "3-1005") when b has no large_area_id. A unit with no buildings:
    error, or left out when drop_empty (nothing to move there)."""
    if "large_area_id" in b.columns:
        city_la = b.drop_duplicates("city_id").set_index("city_id")["large_area_id"]  # city -> LA
        ula = city_la.reindex(cu.index).groupby(cu).first().reindex(units)
        if ula.isna().any() and drop_empty:
            ula = ula.dropna()
        elif ula.isna().any():  # unit city not in buildings
            raise ValueError("city targets: units with no buildings: %s" % list(ula.index[ula.isna()][:10]))
    elif pd.api.types.is_string_dtype(pd.Index(units)):
        ula = pd.Series(pd.Index(units).str.split("-").str[0].astype(int), index=units)
    else:
        raise ValueError("city targets: buildings need large_area_id (unit ids carry no large area)")
    return ula.astype(int)


def rebalance_city_households(households, buildings, year, hh_targets, pop_targets,
                              c_hh=None, c_pop=None, pop_tol=10, check_tol=0.001, rng=None):
    """City HH + HH pop rebalance of one year on whole tables: target check, then shifts, swaps
    and pop shifts (hh_pop_rebalance). Reads only; nothing is written back. Used by the orca step
    models.hh_pop_rebalance and usable on its own (e.g. post-processing selected years of a run).

    Parameters:
      households   DataFrame or orca table, index household_id (int); one row per household
                     building_id     int    building the household lives in (-1 / unknown = unplaced)
                     persons         int    persons in the household
                     income_tercile  int    income third 1..3 (swap segment)
                     with_seniors    int    1 = has a person 65+, else 0 (swap segment)
                     sp_filter       int    < 0 = never moved
      buildings    DataFrame or orca table, index building_id (int); one row per building
                     city_id            int    city of the building (targets are by city)
                     residential_units  int    housing units (room for shifted households)
                     building_type_id   int    81 single-family, 84 mobile home, else multi-family
                     hu_filter          int    0 = may take shifted households
                     sp_filter          int    < 0 = takes no shifted household
                     large_area_id      int    optional; missing: the unit_id prefix (3 of "3-1005")
      year         int    year to rebalance; must lie within the target years (filled yearly)
      hh_targets   str or DataFrame   HH targets: CSV path or frame, one row per city with
                                      city_id (int), unit_id (str), t<year> (float) columns
      pop_targets  str or DataFrame   HH pop targets, same layout and city -> unit as hh_targets
      c_hh         Series or None     large-area HH control (index large_area_id, float);
                                      None = no HH target check
      c_pop        Series or None     large-area HH pop control, same form; None = no pop check
      pop_tol      float   HH pop gap of +-pop_tol persons or less is left alone (default 10)
      check_tol    float   share; target sum vs control off by more: unit targets scaled (0.001)
      rng          numpy Generator or None   random draws; None = get_rng("hh_pop_rebalance", year)

    Returns dict:
      building_id  Series (int)    new building_id of every household, index household_id
      moved        Index (int)     household_ids that moved
      occupied     Series (int)    change in households by building, index building_id; non-zero only
      log          DataFrame       per target unit (index unit_id): large_area_id, target_hh,
                                   hh_before, hh_after, target_pop, pop_before, pop_after,
                                   shift_out, shift_in, swaps, pop_shift_out, pop_shift_in
      check        DataFrame       target check: year, large_area_id, kind (hh / hh_pop), target,
                                   control, gap (share), scaled (bool)
      warnings     list of str     messages for the large areas whose targets were scaled
      summary      str             one-line summary (households moved, errors before / after)"""
    t0 = time.time()  # timer
    cu, H, P = load_city_pop_targets(hh_targets, pop_targets)  # city -> unit, targets [unit x year]
    if year not in H.columns or year not in P.columns:  # no target this year
        raise ValueError("city pop targets: no target for %d" % year)
    b = _table_cols(buildings, ["city_id", "residential_units", "building_type_id", "hu_filter",
                                "sp_filter"], opt=["large_area_id"])  # building attributes
    hh = _table_cols(households, ["building_id", "persons", "income_tercile", "with_seniors",
                                  "sp_filter"])  # household attributes

    ula = _unit_la(b, cu, H.index)  # unit -> LA

    # targets vs controls: scale a large area's unit targets when their sum is off its control;
    # filled year: no check (straight line vs controls)
    if year not in H.attrs.get("given", [year]):
        c_hh = c_pop = None
    th, tp, rows = check_city_pop_targets(H[year], P[year], ula, c_hh, c_pop, check_tol)
    rows.insert(0, "year", year)
    warn = ["!!! [city pop targets] WARNING %d large area %s %s: targets sum %.0f vs control %.0f "
            "(%+.2f%%), targets scaled to the control" % (year, r.large_area_id, r.kind, r.target,
                                                          r.control, 100 * r.gap)
            for r in rows[rows.scaled].itertuples()]

    # arrays by building position (b*) and household position (h*)
    upos = pd.Series(np.arange(len(th)), index=th.index)  # unit id -> position
    bu = b["city_id"].map(cu).map(upos).fillna(-1).to_numpy(np.int64)  # building unit, -1 none
    bt = b["building_type_id"].to_numpy()
    bc = np.where(bt == 81, 0, np.where(bt == 84, -1, 1)).astype(np.int8)  # class: 0 SF, 1 MF, -1 mobile home
    bres = b["residential_units"].fillna(0).to_numpy(np.int64)  # housing units
    bok = ((bres > 0) & (b["hu_filter"] == 0) & (b["sp_filter"] >= 0)).to_numpy()  # can take a shift
    hb = b.index.get_indexer(hh["building_id"].to_numpy())  # household building position, -1 unplaced
    hp = hh["persons"].to_numpy(np.int64)  # persons
    hs = (hh["income_tercile"].to_numpy(np.int64) * 2  # segment: income third x senior
          + hh["with_seniors"].to_numpy(np.int64))
    hok = (hh["sp_filter"].fillna(-1) >= 0).to_numpy()  # movable

    # rebalance
    nb, log = hh_pop_rebalance(  # new building positions, per-unit log
        hb, hp, hs, hok, bu, bc, bres, bok, ula.to_numpy(), th.to_numpy(), tp.to_numpy(),
        tol=pop_tol, rng=rng if rng is not None else get_rng("hh_pop_rebalance", year))

    # results by id
    ch = np.flatnonzero(nb != hb)  # moved households
    bid = hh["building_id"].copy()
    bid.iloc[ch] = b.index.to_numpy()[nb[ch]].astype(bid.dtype)  # new building_id (households dtype)
    d = np.bincount(nb[nb >= 0], minlength=len(b)) - np.bincount(hb[hb >= 0], minlength=len(b))
    k = np.flatnonzero(d)  # buildings whose household count changed (shifts, pop shifts)
    log.index = th.index.rename("unit_id")
    e_hh = (log.hh_after - log.target_hh).abs().sum() / log.target_hh.sum()  # HH error after
    e0 = (log.pop_before - log.target_pop).abs().sum() / log.target_pop.sum()  # pop error before
    e_pop = (log.pop_after - log.target_pop).abs().sum() / log.target_pop.sum()  # pop error after
    msg = ("[hh_pop_rebalance] %d: %d households moved (%d shifts, %d swaps, %d pop shifts) | "
           "HH error %.2f%% | pop error %.2f%% -> %.2f%% | %.1fs"
           % (year, len(ch), int(log.shift_out.sum()), int(log.swaps.sum()) // 2,
              int(log.pop_shift_out.sum()), 100 * e_hh, 100 * e0, 100 * e_pop, time.time() - t0))
    return {"building_id": bid, "moved": hh.index[ch],
            "occupied": pd.Series(d[k], index=b.index[k]), "log": log, "check": rows,
            "warnings": warn, "summary": msg}


# ---------------------------------------------------------------------------
# City job rebalance (orca step job_rebalance in models.py): each year, after ELCM and the job
# scaling, shift a few jobs between target units of the same large area toward the unit job
# targets by sector x home-based status. Shifts only (no swaps: building types suit sectors
# differently). Reuses the HH rebalance helpers: targets, control check, unit -> LA, flows.
# Entry point outside the simulation: rebalance_city_jobs.
# ---------------------------------------------------------------------------
_CITY_JOB_T = {}  # loaded job targets, by path; read once per run
JOB_TARGET_KEYS = ["sector_id", "home_based_status"]


def _city_key(la, name):
    """(large area, name) match key: '(County)' suffix, case, spaces and punctuation dropped."""
    n = pd.Series(name, dtype=str).str.replace(r"\s*\(.*\)$", "", regex=True)
    return list(zip(pd.Series(la).astype(int), n.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)))


def city_job_targets_from_review(review, cities):
    """Review target table -> job target layout (city_id, unit_id, sector_id, home_based_status,
    t<year>). review: path or DataFrame, long by year (unit_id, la, name, year, sector
    'sector_NN' / 'all', jobs_target, jobs_target_outside_home); non-home-based target =
    jobs_target_outside_home, home-based = jobs_target - jobs_target_outside_home; 'all' rows
    dropped. cities: DataFrame (index city_id; large_area_id, city_name), matched on large area
    and name."""
    r = pd.read_csv(review) if isinstance(review, (str, os.PathLike)) else review
    r = r[r["sector"] != "all"]
    # city_id from (large area, name); every unit must match one city
    u = r.drop_duplicates("unit_id")
    ck = dict(zip(_city_key(cities["large_area_id"], cities["city_name"]), cities.index))
    cid = pd.Series([ck.get(k) for k in _city_key(u["la"], u["name"])], index=u["unit_id"].to_numpy())
    if cid.isna().any():
        raise ValueError("city job targets: units with no city: %s" % list(cid.index[cid.isna()][:10]))
    # one row per unit x sector x status x year, then wide t<year>
    sec = r["sector"].str.extract(r"(\d+)$")[0].astype(int)
    base = pd.DataFrame({"unit_id": r["unit_id"].to_numpy(), "sector_id": sec.to_numpy(),
                         "year": r["year"].to_numpy()})
    nh = r["jobs_target_outside_home"].to_numpy(float)
    long = pd.concat([base.assign(home_based_status=0, t=nh),
                      base.assign(home_based_status=1, t=r["jobs_target"].to_numpy(float) - nh)])
    w = long.pivot_table(index=["unit_id"] + JOB_TARGET_KEYS, columns="year", values="t", aggfunc="first")
    w.columns = ["t%d" % y for y in w.columns]
    w = w.reset_index()
    w.insert(0, "city_id", w["unit_id"].map(cid).astype(int))
    return w


def load_city_job_targets(job_targets, cities=None):
    """(city -> unit, job targets [(unit_id, sector_id, home_based_status) x every year]).
    job_targets: file path (cached) or DataFrame, one row per city, sector and home-based
    status: city_id, unit_id, sector_id, home_based_status, t<year>; or the review layout
    (no city_id; see city_job_targets_from_review, needs cities)."""
    def _load(t):
        t = pd.read_csv(t) if isinstance(t, (str, os.PathLike)) else t
        if "city_id" not in t.columns and "jobs_target_outside_home" in t.columns:  # review layout
            if cities is None:
                raise ValueError("city job targets: review layout needs the cities table")
            t = city_job_targets_from_review(t, cities)
        return load_city_targets(t, JOB_TARGET_KEYS)
    if not isinstance(job_targets, (str, os.PathLike)):
        return _load(job_targets)
    k = str(job_targets)
    if k not in _CITY_JOB_T:
        _CITY_JOB_T[k] = _load(job_targets)
    return _CITY_JOB_T[k]


def job_rebalance(jb, jg, jhb, jok, bu, bt, bcap, bok, ula, T, tol=5, rng=None):
    """One year's job shifts, all numpy. Targets are first scaled to the placed totals of each
    large area x group. A job moves only to a building of its own building type in the receiving
    unit; when that unit has no room in that type, to the types where jobs of its group are found
    (region-wide), drawn by their share. Never into a building without jobs of its home-based
    status, never above capacity.

    Jobs (one entry per job, jobs table order):
      jb   int: row position of the job's building in the building arrays (-1 = unplaced)
      jg   int: group position (column of T), a sector x home-based status; -1 = no target
      jhb  int: home-based status, 0 = non-home-based, 1 = home-based
      jok  bool: may be moved
    Buildings (one entry per building, buildings table order):
      bu   int: target unit position (row of T) of the building's city; -1 = in no unit
      bt   int: building type
      bcap int [buildings x 2]: capacity, column 0 non-home-based (job spaces), column 1
           home-based (households)
      bok  bool: may receive jobs
    Target units:
      ula  int [units]: large area of the unit; jobs move only inside a large area
      T    float [units x groups]: job target this year
    Settings:
      tol  job gap of +-tol jobs or less in a unit x group is left alone
      rng  numpy Generator; None = unseeded
    Returns (new jb, log frame per unit x group: target, jobs before / after, shift_out,
    shift_in, of which by fallback type)."""
    rng = rng or np.random.default_rng()
    U, G, B = T.shape[0], T.shape[1], len(bu)
    jb = jb.copy()
    pl = jb >= 0  # placed
    ju = np.where(pl, bu[np.maximum(jb, 0)], -1)  # job unit, -1 none
    on = (ju >= 0) & (jg >= 0)  # jobs in a target unit and group
    jok = jok & on
    X0 = np.zeros((U, G))
    np.add.at(X0, (ju[on], jg[on]), 1)  # jobs by unit x group, before
    T = np.asarray(T, float).copy()
    for la in np.unique(ula):  # scale targets to the placed LA x group totals
        m = ula == la
        s = T[m].sum(0)
        T[m] *= np.where(s > 0, X0[m].sum(0) / np.where(s > 0, s, 1), 0)

    # building occupancy by home-based status, room and "has jobs" (no move into an empty building)
    occ = np.zeros((B, 2), np.int64)
    np.add.at(occ, (jb[pl], jhb[pl]), 1)
    occ0 = occ.copy()
    okb = bok & (bu >= 0)
    free = np.where(okb[:, None], np.maximum(bcap - occ, 0), 0)  # room by status

    # building types of each group, region-wide: (types, share) for the fallback
    gt = pd.crosstab(jg[pl & (jg >= 0)], bt[jb[pl & (jg >= 0)]])
    gtypes = {g: (r.index[r > 0].to_numpy(), (r[r > 0] / r.sum()).to_numpy()) for g, r in gt.iterrows()}

    # lookups: receiving buildings by unit; movable jobs by unit x group
    bpos = pd.Series(np.flatnonzero(okb)).groupby(bu[okb]).apply(np.asarray).to_dict()
    jpos = {k: list(rng.permutation(v)) for k, v in
            pd.Series(np.flatnonzero(jok)).groupby([ju[jok], jg[jok]]).apply(np.asarray).items()}

    out_, in_, fb_ = np.zeros((U, G), np.int64), np.zeros((U, G), np.int64), np.zeros((U, G), np.int64)
    for la in np.unique(ula):  # moves stay inside a large area
        m = np.flatnonzero(ula == la)
        for g in range(G):
            for a, b, n in _band_flows(T[m, g], X0[m, g], tol):  # n jobs from unit i to unit j
                i, j = m[a], m[b]
                src = jpos.get((i, g), [])
                if not src or n <= 0:
                    continue
                h = int(jhb[src[0]])  # home-based status of the group
                E = bpos.get(j, np.array([], np.int64))
                E = E[(free[E, h] > 0) & (occ[E, h] > 0)]  # room, and already has jobs of this status
                if not len(E):
                    continue
                cand = np.array(src)  # random order
                xs = bt[jb[cand]]  # building type of each candidate
                room = pd.Series(free[E, h]).groupby(bt[E]).sum()  # room by type in j

                # exact type: a job of type X into a type X building of j, up to the room of X
                rk = pd.Series(np.arange(len(cand))).groupby(xs).cumcount().to_numpy()  # rank within type
                ok = rk < room.reindex(xs).fillna(0).to_numpy()
                take = np.flatnonzero(ok)[:n]
                moved = []
                for X_ in np.unique(xs[take]):
                    c = cand[take[xs[take] == X_]]
                    e = E[bt[E] == X_]
                    sl = rng.permutation(np.repeat(e, free[e, h]))[:len(c)]  # random free spaces
                    moved.append((c, sl, False))
                    np.subtract.at(free[:, h], sl, 1)

                # fallback: jobs whose type has no room in j, into types of the group, by share
                rem = n - len(take)
                if rem > 0 and g in gtypes:
                    ty, sh = gtypes[g]
                    left = np.flatnonzero(~ok)[:rem]
                    e = E[np.isin(bt[E], ty)]
                    e = e[free[e, h] > 0]
                    if len(left) and len(e):
                        sl = np.repeat(e, free[e, h])
                        w = pd.Series(sh, index=ty).reindex(bt[sl]).to_numpy()
                        k = min(len(left), len(sl))
                        sl = rng.choice(sl, k, replace=False, p=w / w.sum())
                        moved.append((cand[left[:k]], sl, True))
                        np.subtract.at(free[:, h], sl, 1)

                # move: building, occupancy, room of the buildings left, lookups, log
                for c, sl, fb in moved:
                    old = jb[c]
                    jb[c] = sl
                    np.subtract.at(occ[:, h], old, 1)
                    np.add.at(occ[:, h], sl, 1)
                    f = old[okb[old]]  # buildings left: room back, within capacity
                    free[f, h] = np.maximum(bcap[f, h] - occ[f, h], 0)
                    out_[i, g] += len(c)
                    in_[j, g] += len(c)
                    fb_[j, g] += len(c) if fb else 0
                done = set(np.concatenate([c for c, _, _ in moved]).tolist()) if moved else set()
                jpos[(i, g)] = [x for x in src if x not in done]

    # guards and log
    ju1 = np.where(jb >= 0, bu[np.maximum(jb, 0)], -1)
    X1 = np.zeros((U, G))
    np.add.at(X1, (ju1[on], jg[on]), 1)  # jobs by unit x group, after
    for la in np.unique(ula):  # LA x group totals must not change
        m = ula == la
        if not np.array_equal(X1[m].sum(0), X0[m].sum(0)):
            raise AssertionError('job_rebalance changed large area %s totals' % la)
    occ1 = np.zeros((B, 2), np.int64)
    np.add.at(occ1, (jb[jb >= 0], jhb[jb >= 0]), 1)
    over = occ1 > np.maximum(bcap, occ0)
    if over.any():  # no building above its capacity (or its old count)
        raise AssertionError('job_rebalance overfilled %d buildings' % int(over.any(1).sum()))
    if ((occ1 > 0) & (occ0 == 0)).any():  # no job into a building without jobs of its status
        raise AssertionError('job_rebalance moved jobs into empty buildings')
    u, g = np.meshgrid(np.arange(U), np.arange(G), indexing='ij')
    log = pd.DataFrame({'unit': u.ravel(), 'group': g.ravel(), 'large_area_id': ula[u.ravel()],
                        'target': T.ravel(), 'jobs_before': X0.ravel(), 'jobs_after': X1.ravel(),
                        'shift_out': out_.ravel(), 'shift_in': in_.ravel(), 'fallback_in': fb_.ravel()})
    return jb, log[(log.target > 0) | (log.jobs_before > 0)]


def rebalance_city_jobs(jobs, buildings, year, job_targets, controls=None, tol=5, check_tol=0.001,
                        rng=None, large_areas=None, cities=None, hb_per_unit=2, open_btypes=(),
                        closed_buildings=()):
    """City job rebalance of one year on whole tables: target check, then shifts (job_rebalance).
    Reads only; nothing is written back. Used by the orca step models.job_rebalance and usable on
    its own (e.g. post-processing selected years of a run).

    Parameters:
      jobs         DataFrame or orca table, index job_id (int); one row per job
                     building_id        int    building of the job (-1 = unplaced, not moved)
                     sector_id          int    employment sector
                     home_based_status  int    0 = non-home-based, 1 = home-based
      buildings    DataFrame or orca table, index building_id (int); one row per building
                     city_id                   int    city of the building (targets are by city)
                     building_type_id          int    a job moves to its own type (see job_rebalance)
                     job_spaces                int    non-home-based job capacity
                     residential_units         int    with vacant_residential_units: households
                     vacant_residential_units  int    (occupied units); x hb_per_unit = the
                                                      home-based job capacity
                     sp_filter                 int    < 0 = its jobs never move, takes no job
                                                      (except the types in open_btypes)
                     large_area_id             int    optional; missing: the unit_id prefix
      year         int    year to rebalance; must lie within the target years (filled yearly)
      job_targets  str or DataFrame   CSV path or frame, one row per city, sector and home-based
                                      status: city_id (int), unit_id (str; optional, missing =
                                      one unit per city), sector_id (int), home_based_status
                                      (int), t<year> (float); or the review layout (see
                                      city_job_targets_from_review; needs cities)
      controls     Series or None     large-area job control, index (large_area_id, sector_id,
                                      home_based_status), float; None = no target check. Checked
                                      only in the years of the target file (the filled years
                                      are straight lines; the moves are the same either way, the
                                      targets are scaled to the placed jobs)
      tol          float   job gap of +-tol jobs or less in a unit x group is left alone (default 5)
      check_tol    float   share; target sum vs control off by more: the targets scaled (0.001)
      rng          numpy Generator or None   random draws; None = get_rng("job_rebalance", year)
      large_areas  list of int or None   large areas rebalanced; other large areas: no check, no
                                         move, their targets ignored. None = all in the targets
      cities       DataFrame or None   index city_id; large_area_id, city_name: only for the
                                       review layout of job_targets
      hb_per_unit  int     home-based jobs an occupied housing unit can hold (default 2)
      open_btypes  list of int   building types whose sp_filter is ignored here: their jobs
                                 move and they take jobs (e.g. assumptions.PROTECTED_BTYPES)
      closed_buildings  list of int   building_ids closed in any case (no job moves out or in),
                                 e.g. buildings with known jobs from refiner records

    Returns dict:
      building_id  Series (int)    new building_id of every job, index job_id
      moved        Index (int)     job_ids that moved
      log          DataFrame       per unit x sector x home-based status (index unit_id, sector_id,
                                   home_based_status): large_area_id, target, jobs_before,
                                   jobs_after, shift_out, shift_in, fallback_in (moved in to
                                   another building type)
      check        DataFrame       target check: year, large_area_id, sector_id, home_based_status,
                                   target, control, gap (share), scaled (bool)
      warnings     list of str     messages for the large area x sector x status scaled
      summary      str             one-line summary (jobs moved, errors before / after)"""
    t0 = time.time()  # timer
    cu, T = load_city_job_targets(job_targets, cities)  # city -> unit, targets [(unit, sector, hb) x year]
    if year not in T.columns:  # no target this year
        raise ValueError("city job targets: no target for %d" % year)
    if year not in T.attrs.get("given", [year]):  # filled year: no check (straight line vs controls)
        controls = None
    b = _table_cols(buildings, ["city_id", "building_type_id", "job_spaces", "residential_units",
                                "vacant_residential_units", "sp_filter"], opt=["large_area_id"])
    j = _table_cols(jobs, ["building_id", "sector_id", "home_based_status"])
    units = T.index.get_level_values("unit_id").unique()
    ula = _unit_la(b, cu, units, drop_empty=True)  # unit -> LA; units with no buildings left out

    # only the units of the large areas rebalanced; the others keep what the model gives them
    if large_areas is not None:
        ula = ula[ula.isin([int(x) for x in large_areas])]
    units = ula.index
    T = T[T.index.get_level_values("unit_id").isin(units)]
    cu = cu[cu.isin(units)]
    if controls is not None:  # controls of those large areas only
        controls = controls[controls.index.get_level_values(0).isin(ula.unique())]

    # targets vs controls: scale the unit targets of a large area x sector x status when off
    t = T[year]
    grp = pd.Series(list(zip(ula.reindex(t.index.get_level_values(0)).to_numpy(),
                             t.index.get_level_values(1), t.index.get_level_values(2))), index=t.index)
    rows = []
    if controls is not None:
        t, r = scale_targets_to_controls(t, grp, controls, check_tol)
        rows = [g + x[1:] for x in r for g in (tuple(x[0]),)]
    rows = pd.DataFrame(rows, columns=["large_area_id"] + JOB_TARGET_KEYS + ["target", "control",
                                                                            "gap", "scaled"])
    rows.insert(0, "year", year)
    warn = ["!!! [city job targets] WARNING %d large area %s sector %s home_based %s: targets sum "
            "%.0f vs control %.0f (%+.2f%%), targets scaled to the control"
            % (year, r.large_area_id, r.sector_id, r.home_based_status, r.target, r.control, 100 * r.gap)
            for r in rows[rows.scaled].itertuples()]

    # targets as units x groups (group = sector x home-based status)
    W = t.unstack(JOB_TARGET_KEYS).reindex(units).fillna(0.0)
    groups = W.columns  # (sector_id, home_based_status)
    gpos = pd.Series(np.arange(len(groups)), index=groups)

    # arrays by building position (b*) and job position (j*)
    upos = pd.Series(np.arange(len(units)), index=units)  # unit id -> position
    bu = b["city_id"].map(cu).map(upos).fillna(-1).to_numpy(np.int64)  # building unit, -1 none
    bt = b["building_type_id"].to_numpy(np.int64)
    hhs = (b["residential_units"].fillna(0) - b["vacant_residential_units"].fillna(0)).clip(lower=0)
    bcap = np.column_stack([b["job_spaces"].fillna(0).to_numpy(np.int64),  # non-home-based capacity
                            hb_per_unit * hhs.round().to_numpy(np.int64)])  # home-based: per household
    # may receive / give: sp_filter >= 0, or a type opened for this step (protected types)
    bok = ((b["sp_filter"].fillna(-1) >= 0) | b["building_type_id"].isin(list(open_btypes))).to_numpy()
    bok = bok & ~b.index.isin(list(closed_buildings))  # closed in any case (refiner job buildings)
    jb = b.index.get_indexer(j["building_id"].to_numpy())  # job building position, -1 unplaced
    sec = j["sector_id"].astype(np.int64).to_numpy()
    jhb = j["home_based_status"].astype(np.int64).clip(0, 1).to_numpy()
    jg = pd.MultiIndex.from_arrays([sec, jhb]).map(gpos.to_dict().get).to_numpy(dtype=float)
    jg = np.nan_to_num(jg, nan=-1).astype(np.int64)  # group position, -1 no target
    jok = (jb >= 0) & bok[np.maximum(jb, 0)]  # placed, building may give

    # rebalance
    nb, log = job_rebalance(jb, jg, jhb, jok, bu, bt, bcap, bok, ula.to_numpy(), W.to_numpy(),
                            tol=tol, rng=rng if rng is not None else get_rng("job_rebalance", year))

    # results by id
    ch = np.flatnonzero(nb != jb)  # moved jobs
    bid = j["building_id"].copy()
    bid.iloc[ch] = b.index.to_numpy()[nb[ch]].astype(bid.dtype)  # jobs dtype (e.g. int32 in run h5)
    gi = groups[log.pop("group").to_numpy()]
    log.index = pd.MultiIndex.from_arrays([units[log.pop("unit").to_numpy()],
                                           gi.get_level_values(0), gi.get_level_values(1)],
                                          names=["unit_id"] + JOB_TARGET_KEYS)
    e = lambda c: (log[c] - log.target).abs().sum() / max(log.target.sum(), 1)  # error share
    msg = ("[job_rebalance] %d: %d jobs moved (%d to another building type) | job error %.2f%% -> "
           "%.2f%% | %.1fs" % (year, len(ch), int(log.fallback_in.sum()), 100 * e("jobs_before"),
                               100 * e("jobs_after"), time.time() - t0))
    return {"building_id": bid, "moved": j.index[ch], "log": log, "check": rows,
            "warnings": warn, "summary": msg}
