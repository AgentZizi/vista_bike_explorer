import os
import pandas as pd
from utils.data_loader import VistaDataLoader

if __name__ == "__main__":
    vdl = VistaDataLoader("src/config.yml")
    vdl.load_vista_data()
    # print(vdl.data['household'].shape)
    # print(vdl.data['person'].shape)
    # print(vdl.data['trips'].shape)
    # print(vdl.data['stops'].shape)
    # for col in vdl.data['trips'].columns:
    #     print(col)

    # go through t_mode1 to t_mode9 columns and find if any of them is 'Bicycle'
    # classify as bike trip if any of the t_mode1 to t_mode9 is 'Bicycle'
    mode_cols = [f't_mode{i}' for i in range(1, 10)]
    bike_share_income = vdl.data['trips'].copy()
    bike_share_income['t_is_bike'] = bike_share_income[mode_cols].apply(lambda x: 'Bicycle' if 'Bicycle' in x.values else 'Other', axis=1)

    # fix hh_totalbikes 'Missing/Refused': if t_is_bike is 'Bicycle', set hh_totalbikes to 1, else 0
    bike_share_income['hh_totalbikes'] = bike_share_income['hh_totalbikes'].replace('Missing/Refused', None)
    bike_share_income.loc[(bike_share_income['hh_totalbikes'].isnull()) & (bike_share_income['t_is_bike'] == 'Bicycle'), 'hh_totalbikes'] = 1
    bike_share_income.loc[(bike_share_income['hh_totalbikes'].isnull()) & (bike_share_income['t_is_bike'] == 'Other'), 'hh_totalbikes'] = 0
    
    # convert hh_totalbikes and hh_totalvehs to numeric
    bike_share_income['hh_totalbikes'] = pd.to_numeric(bike_share_income['hh_totalbikes'], errors='coerce').fillna(0).astype(int)
    bike_share_income['hh_totalvehs'] = pd.to_numeric(bike_share_income['hh_totalvehs'], errors='coerce').fillna(0).astype(int)
    # create grouping for hh_totalvehs and hh_totalbikes: 0, 1, 2+
    bike_share_income['hh_totalvehs_group'] = pd.cut(bike_share_income['hh_totalvehs'], bins=[0, 1, 2, float('inf')], labels=['0', '1', '2+'], include_lowest=True, right=False)
    bike_share_income['hh_totalbikes_group'] = pd.cut(bike_share_income['hh_totalbikes'], bins=[0, 1, 2, float('inf')], labels=['0', '1', '2+'], include_lowest=True, right=False)

    grouping_cols = ['hh_homelga', 'hh_totalvehs_group', 'hh_totalbikes_group', 'hh_hhinc_group', 't_is_bike']
    bike_share_summary = bike_share_income.groupby(grouping_cols).agg({'t_trippoststratweight': 'sum'}).reset_index()
    # group and aggregate by sum of weights
    bike_share_summary = bike_share_summary.pivot_table(index=['hh_homelga', 'hh_totalvehs_group', 'hh_totalbikes_group', 'hh_hhinc_group'], columns='t_is_bike', values='t_trippoststratweight', fill_value=0).reset_index()
    bike_share_summary.columns.name = None
    bike_share_summary = bike_share_summary.rename(columns={'Bicycle': 'bike_trips', 'Other': 'other_trips'})
    bike_share_summary['total_trips'] = bike_share_summary['bike_trips'] + bike_share_summary['other_trips']
    bike_share_summary['bike_trip_share'] = bike_share_summary['bike_trips'] / bike_share_summary['total_trips']
    bike_share_summary = bike_share_summary.sort_values(by=['hh_homelga', 'hh_totalvehs_group', 'hh_totalbikes_group', 'hh_hhinc_group'])
    bike_share_summary['bike_trip_share'] = bike_share_summary['bike_trip_share'].fillna(0)
    # filter out rows where total_trips is 0
    bike_share_summary = bike_share_summary[bike_share_summary['total_trips'] > 0]

    # group income categories
    income_mapping = {
        '$1-$149 ($1-$7,799)': '$1-$499 ($1-$25,999)',
        '$150-$299 ($7,800-$15,599)': '$1-$499 ($1-$25,999)',
        '$300-$399 ($15,600-$20,799)': '$1-$499 ($1-$25,999)',
        '$400-$499 ($20,800-$25,999)': '$1-$499 ($1-$25,999)',
        '$500-$649 ($26,000-$33,799) ': '$500-$999 ($26,000-$51,999)',
        '$650-$799 ($33,800-$41,599)': '$500-$999 ($26,000-$51,999)',
        '$800-$999 ($41,600-$51,999)': '$500-$999 ($26,000-$51,999)',
        '$1,000-$1,249 ($52,000-$64,999)': '$1,000-$1,749 ($52,000-$90,999)',
        '$1,250-$1,499 ($65,000-$77,999)': '$1,000-$1,749 ($52,000-$90,999)',
        '$1,500-$1,749 ($78,000-$90,999)': '$1,000-$1,749 ($52,000-$90,999)',
        '$1,750-$1,999 ($91,000-$103,999)': '$1,750-$1,999 ($91,000-$103,999)',
        '$2,000-$2,499 ($104,000-$129,999)': '$2,000-$2,499 ($104,000-$129,999)',
        '$2,500-$2,999 ($130,000-$155,999)': '$2,500-$2,999 ($130,000-$155,999)',
        '$3,000-$3,499 ($156,000-$181,999)': '$3,000-$3,499 ($156,000-$181,999)',
        '$3,500-$3,999 ($182,000-$207,999)': '$3,500-$3,999 ($182,000-$207,999)',
        '$4,000-$4,499 ($208,000-$233,999)': '$4,000-$4,999 ($208,000-$259,999)',
        '$4,500-$4,999 ($234,000-$259,999)': '$4,000-$4,999 ($208,000-$259,999)',
        '$5,000-$5,999 ($260,000-$311,999)': '$5,000 or more ($260,000 or more)',
        '$6,000-$7,999 ($312,000-$415,999)': '$5,000 or more ($260,000 or more)',
        '$8,000 or more ($416,000 or more)': '$5,000 or more ($260,000 or more)'
    }
    bike_share_summary['hh_hhinc_group'] = bike_share_summary['hh_hhinc_group'].map(income_mapping)

    os.makedirs('output', exist_ok=True)
    bike_share_summary.to_csv('output/bike_share_by_income_vehs_bikes.csv', index=False)

    print(bike_share_summary['hh_hhinc_group'].value_counts())