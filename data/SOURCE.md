# Data source

- File: `apachejit_total.csv` (ApacheJIT, Keshavarz & Nagappan, MSR 2022)
- Downloaded: 2026-11-22 from https://raw.githubusercontent.com/hosseinkshvrz/apachejit/master/dataset/apachejit_total.csv
- Repository commit at download time: `ddfd547ff8e3d3725f6a1fd0f177c0ebe085a4b5`
- SHA-256: `5097cbbbab8c4611a709b3cf95ac5c9fe5f62e619bab081911a2a247ddbed4e0`
- License: not stated in the repository (cite the MSR 2022 paper and the repository).
- The provided `apachejit_train.csv` / `apachejit_test_*.csv` are not used; splits are made by year from this file (see SWE402_plan.md, 평가 설계).

## Commit links (as-of training label dates)

- Files: 14 files `data/commit_links_<KEY>.csv` for `<KEY>` in `{AMQ, CAMEL, CASSANDRA, FLINK, GROOVY, HBASE, HDFS, HIVE, IGNITE, KAFKA, MAPREDUCE, SPARK, ZEPPELIN, ZOOKEEPER}` (no `HADOOP` common file; 17,971,550 bytes in total).
- Downloaded: 2026-11-29 from `https://raw.githubusercontent.com/hosseinkshvrz/apachejit/ddfd547ff8e3d3725f6a1fd0f177c0ebe085a4b5/data/commit_links_<KEY>.csv` (same repository commit `ddfd547ff8e3d3725f6a1fd0f177c0ebe085a4b5`).
- Usage: these files are used only to date training labels (as-of labels), never as model features.
- SHA-256:
  - `1c16e774252d9b4a30757c4f48f5f68e71f3948a52e85b996658f2fad5b1931a`  `commit_links_AMQ.csv`
  - `e6675d0b122eab87405539a713aa4778f1d0665cf2342e6efc3790149a80efc4`  `commit_links_CAMEL.csv`
  - `6aa993e5a060b6129bb375bdf869fef535fd39d224a3e10be979aab8255b0bed`  `commit_links_CASSANDRA.csv`
  - `2b0e951c80e81b7335117bf8b0f989a8fa7fec8a695bf9c5682cad270741b3e6`  `commit_links_FLINK.csv`
  - `0d46929958f5406329e52443c0f2c337e4101240788fd4309ccc3f496d24e5db`  `commit_links_GROOVY.csv`
  - `1e3f73ef4127ead146c363ffaf2e052fdc6dcefc4ca0f44ce77688d1ba93d034`  `commit_links_HBASE.csv`
  - `6a4d248cc7584df376e82c0ed3659a98bdde8f182006031656666b44ca894fc6`  `commit_links_HDFS.csv`
  - `09fabcdd3e7ef5274fc24d93fde197084522caa5283e26956f4b31a2d6e5707a`  `commit_links_HIVE.csv`
  - `dd7ae2096593f794df4c0a536ea7275586c272085c2cdcf60ac5ef0e22b7048a`  `commit_links_IGNITE.csv`
  - `d25093c828b00eb44ddacf4664dcfd97dffacbec4c331765a267e647dbc7e6ae`  `commit_links_KAFKA.csv`
  - `64241be4cf711e1a2dcf44db37bf2cf991703a9634a0159ac6e8f1a6ffc8ac6a`  `commit_links_MAPREDUCE.csv`
  - `8429cd8c17d0d3ad15bcd15d9b972d0e8c033af9d4dd72cc73afa3a9b4b075d7`  `commit_links_SPARK.csv`
  - `83ad89231f057f73952d8044428bf87d6301e169c76a67767de5f3aad5d6aaef`  `commit_links_ZEPPELIN.csv`
  - `25e3ca9dbe494e0b9bffe16a95424f972120c602c6c34943300345a4cc39e312`  `commit_links_ZOOKEEPER.csv`

## Jira issue lists and issue-to-commit maps (as-of Filter 1)

- Files: 21 files in `data/jira/` (8,806,534 bytes in total):
  - 7 Jira bug lists by creation year: `data/jira/{2010,2011,2012,2013,2014,2015,2016}.csv` (2017-2019 issue lists were not downloaded: locked test period).
  - 14 issue-to-commit maps: `data/jira/<KEY>.csv` for `<KEY>` in `{AMQ, CAMEL, CASSANDRA, FLINK, GROOVY, HBASE, HDFS, HIVE, IGNITE, KAFKA, MAPREDUCE, SPARK, ZEPPELIN, ZOOKEEPER}`.
- Downloaded: 2026-11-29 from `https://raw.githubusercontent.com/hosseinkshvrz/apachejit/ddfd547ff8e3d3725f6a1fd0f177c0ebe085a4b5/data/<file>` (same repository commit `ddfd547ff8e3d3725f6a1fd0f177c0ebe085a4b5`).
- Usage: these files are used only to date training labels (as-of Filter 1), never as model features; 2017-2019 issue lists were not downloaded.
- SHA-256:
  - `163865b7bbfb32f9be1b1a516ca6d1373e8690eda37ca182c074df146d2e911d`  `2010.csv`
  - `b9c5e5f077f9613358d095d89d2ffb20dcf25f26a7ab3c9ebb154b58eb7805d9`  `2011.csv`
  - `2c7ed2ac3085fe77fe55efd46857124d98d423be13e826e5ff78bb70024739d3`  `2012.csv`
  - `e00a1ae94dd9b852af71a8106aebf1cde581df0ddc0b5f1a5c30fd969858211d`  `2013.csv`
  - `35c858251ebbe31cb0c6b89bc6bfad7cfae601181f18ca9e7d6bb37ea698054b`  `2014.csv`
  - `10746313808b9251d4f7c74050921d2bc68d5ab5e2b666ec888529ae2a26e88f`  `2015.csv`
  - `5e9404cfd688ffc9729c4ff12fb8c11c62376cd17b23e56743b62ae256178ca9`  `2016.csv`
  - `409ef57246f737537b4a86390a15c74ca09bf9048f58b81898cca0d803d8d505`  `AMQ.csv`
  - `56d64486d1d35d88dad33e4638a8fece0bf5e8073c5fe01225c1e2d385994a4e`  `CAMEL.csv`
  - `118d4f7fe81e1c46216435f2bec33c28fdf64fd0ac0dfd9bf98bbe1ecf3adf51`  `CASSANDRA.csv`
  - `9b78753a51a1fd0f055573ae7e7f152372341c813f13619e3a72b45136bb2380`  `FLINK.csv`
  - `561990309a2bf0c3f31c81f212e410548e02e1b412ec6e7d6abd2a403701f025`  `GROOVY.csv`
  - `d55e16af0639f7b1db8f9f982d22a90160bf8339980ea164c2708ed5113f2f7f`  `HBASE.csv`
  - `b3891590a1d0a114a3c7e31d4a99cf013c74e825559e98c4cdcbc169447c2790`  `HDFS.csv`
  - `c92a0891c7c7794207efa50f33fbe062beef46d2a6c298f993d561558082c8aa`  `HIVE.csv`
  - `5bb475b57bd3f34db55b251b86562999876c4f20026635630751239b05871a27`  `IGNITE.csv`
  - `4fc28078b0dec051880e641805c52590d75bc4a6da37ee36b12bd44b2c261df2`  `KAFKA.csv`
  - `297c12c70e52999f2879bce3b338b86325bb06e099d576afd045eaff99750973`  `MAPREDUCE.csv`
  - `48895fa2088e1d2e550665fe1e010535312ae75228853961ddbd7076f5de3a7b`  `SPARK.csv`
  - `24f91d5fbf996b6dd7d7c66c815718e9ae943173ff5ce24578ddb14d6d6fa2ef`  `ZEPPELIN.csv`
  - `ea6bcfe7972d91a9b64c01dc6d74453f2a5668f16ea636cc158ae4767e7947ef`  `ZOOKEEPER.csv`
