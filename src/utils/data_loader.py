import pandas as pd
import yaml

class VistaDataLoader:
    def __init__(self, config_path):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        self.data = {}
        self._raw_data = {}

    def load_vista_data(self):
        # First load raw CSV files
        for dataset in self.config['data']:
            name = dataset['name']
            path = dataset['path']
            self._raw_data[name] = pd.read_csv(path)
        
        # Then create processed tables
        self.data['household'] = self._load_household_table()
        self.data['person'] = self._load_person_table()
        self.data['trips'] = self._load_trip_table()
        self.data['stops'] = self._load_stops_table()
        
        return self.data
    
    def _standardize_weights(self, df, weight_prefix):
        """Helper method to standardize weight columns"""
        # Set the main weight column
        main_weight_col = f'{weight_prefix}poststratweight'
        
        # Drop all weight columns (main and grouped ones)
        weight_cols_to_drop = [col for col in df.columns if 'poststratweight_' in col]
        df = df.drop(columns=weight_cols_to_drop)
        
        return df

    def _load_household_table(self):
        """Load household table only with proper weights"""
        household = self._raw_data['Household'].add_prefix('hh_').copy()
        household = self._standardize_weights(household, 'hh_hh')
        return household

    def _load_person_table(self):
        """Load person table joined with household, with proper weights"""
        household = self._raw_data['Household'].add_prefix('hh_')
        person = self._raw_data['Person'].add_prefix('p_').copy()
        
        merged = household.merge(person, left_on='hh_hhid', right_on='p_hhid', how='inner')
        merged = self._standardize_weights(merged, 'p_pers')
        return merged

    def _load_trip_table(self):
        """Load trip table joined with household and person, with proper weights"""
        household = self._raw_data['Household'].add_prefix('hh_')
        person = self._raw_data['Person'].add_prefix('p_')
        trips = self._raw_data['Trips'].add_prefix('t_').copy()
        
        merged = household.merge(person, left_on='hh_hhid', right_on='p_hhid', how='inner')
        merged = merged.merge(trips, left_on='p_persid', right_on='t_persid', how='inner')
        merged = self._standardize_weights(merged, 't_trip')
        return merged

    def _load_stops_table(self):
        """Load stops table joined with all other tables, with proper weights"""
        household = self._raw_data['Household'].add_prefix('hh_')
        person = self._raw_data['Person'].add_prefix('p_')
        trips = self._raw_data['Trips'].add_prefix('t_')
        stops = self._raw_data['Stops'].add_prefix('s_').copy()

        merged = household.merge(person, left_on='hh_hhid', right_on='p_hhid', how='inner')
        merged = merged.merge(trips, left_on='p_persid', right_on='t_persid', how='inner')
        merged = merged.merge(stops, left_on='t_tripid', right_on='s_tripid', how='inner')
        merged = self._standardize_weights(merged, 's_stop')
        return merged