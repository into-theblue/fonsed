# How To Use

## Code
In the work we validate our two-phase approach for different network dynamics (FHN, HR, Kura, Ross, SB) and different topologies. For the ease of use we organize the code for each dynamics respectively, e.g., `../code/HR`, so that you can run the inference of each dynamics independently. 

The folder `../code/Inferrability` includes the code for exploring the inferrability of network dynamics. 

The folder `../code/Robustness` includes the code for exploring the necessity of each sub-step of our two-phase approach, and the robustness against noisy and incomplete data, and also the comparison between SINDy and our approach against noisy and incomplete data.

The folder `../code/RealData` includes the code for inferring epidemic model with real data (H1N1), and the comparison between inference results and real cumulative number of cases (H1N1, SARS and COVID-19).

## Data
`../data/GroundTruths`: The true equations of the several network dynamics, which were used to calculate the accuracy of the corresponding inferred dynamics.

`../data/Networks`: Sythetic and empirical network topologies used in this work.

`../data/RawDataOfInferred`: The raw data of the inferred results for different network dynamics, which were obtained by our two-phase approach.

`../data/Robustness`: The noisy activity and incomplete topologies data, and also the raw data of the results shown in robustness test in our paper which were obtained by our two-phase approach and demonstrate its robustness against noises and incompleteness.

`../data/RealEpidemicData`: The populations of countries/regions, number of flights between countries/regions organized as an adjacency matrix, preprocessed datasets of H1N1, SARS and COVID-19, and also the raw data of inferring epidemic model which we obtained by our two-phase approach.

## Results
All figures shown in our paper, and also the data of the inferred results and analyses.

## Troubleshooting
If you would like to use the code in your research and have any questions, you can reach out to us via email [eegyan@gmail.com](mailto:eegyan@gmail.com).

