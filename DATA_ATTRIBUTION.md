# Data attribution

The prepared data artifacts used in the experiments are derived from the following datasets. The original raw archives are not included.

## Smart-Grid Smart-City (SGSC)

- Source: Smart-Grid Smart-City Customer Trial Data, Electricity Use Interval Reading.
- Publisher: Australian Government Department of Climate Change, Energy, the Environment and Water (Data.gov.au catalogue).
- Dataset: https://data.gov.au/data/dataset/smart-grid-smart-city-customer-trial-data
- Licence: Creative Commons Attribution 3.0 Australia (CC BY 3.0 AU), https://creativecommons.org/licenses/by/3.0/au/.
- Processing: selection of 400 households for 2013, construction of annual consumption matrices, household-level normalisation, profile extraction, household-disjoint partitioning and behavioural clustering.

## Low Carbon London (LCL)

- Source: SmartMeter Energy Consumption Data in London Households.
- Author and maintainer: UK Power Networks.
- Dataset: https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d
- Licence: Creative Commons Attribution, as listed by London Datastore. The version is not specified on the catalogue page.
- Processing: selection of 400 households per tariff cohort (LCL-Std and LCL-dToU) for 2013, duplicate handling, missing-value imputation, construction of annual consumption matrices, household-level normalisation, profile extraction, household-disjoint partitioning and behavioural clustering.

## Scope

The prepared artifacts are modified subsets and derived representations of the source datasets. The source data remain subject to their respective licences and any applicable privacy requirements. Any software licence adopted for this repository does not replace the source data licences. No endorsement by the original data providers is implied.

The preprocessing methods are described in the corresponding raw-data preparation guides and preprocessing notebooks in `notebooks/`.
