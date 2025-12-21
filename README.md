This repository is part of materials to be submitted to MSBD6910A per course requires.

To reproduce the experimental results:
1. Download TPC-H_Tools_v3.0.1.zip from https://www.tpc.org/tpc_documents_current_versions/current_specifications5.asp
2. After unzip, go to the /dbgen folder and configure database(if using a MAC, try duckDB)
3. then go to command line and execute: ./dbgen -s 1 (here 1 was the weight, can be tuned accordingly to generate data)
4. Run the new_R2T.py if all packages required are ready.
5. Then the experimental results would be shown in output log and plots drawn from the code.
