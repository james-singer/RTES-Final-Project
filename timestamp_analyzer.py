import re
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np

# === User Settings ===
USE_10HZ = True  # Set to False to analyze 1 Hz timing
TIMESTAMP_TEXT = """
event_16-10-03.520509.ppm  event_16-10-37.914853.ppm  event_16-11-14.014845.ppm  event_16-11-50.114852.ppm  event_16-12-26.314797.ppm
event_16-10-03.620522.ppm  event_16-10-38.014858.ppm  event_16-11-14.114853.ppm  event_16-11-50.214866.ppm  event_16-12-26.414804.ppm
event_16-10-03.720524.ppm  event_16-10-38.114873.ppm  event_16-11-14.214851.ppm  event_16-11-50.314865.ppm  event_16-12-26.514812.ppm
event_16-10-03.820529.ppm  event_16-10-38.214855.ppm  event_16-11-14.314837.ppm  event_16-11-50.414855.ppm  event_16-12-26.614788.ppm
event_16-10-03.920544.ppm  event_16-10-38.414799.ppm  event_16-11-14.414867.ppm  event_16-11-50.514857.ppm  event_16-12-26.714791.ppm
event_16-10-04.020555.ppm  event_16-10-38.514798.ppm  event_16-11-14.514823.ppm  event_16-11-50.614852.ppm  event_16-12-26.814801.ppm
event_16-10-04.120547.ppm  event_16-10-38.514857.ppm  event_16-11-14.614858.ppm  event_16-11-50.714844.ppm  event_16-12-26.914792.ppm
event_16-10-04.220562.ppm  event_16-10-38.614888.ppm  event_16-11-14.714849.ppm  event_16-11-50.814857.ppm  event_16-12-27.015495.ppm
event_16-10-04.320567.ppm  event_16-10-38.714876.ppm  event_16-11-14.814837.ppm  event_16-11-50.914864.ppm  event_16-12-27.114782.ppm
event_16-10-04.452581.ppm  event_16-10-38.914791.ppm  event_16-11-14.914843.ppm  event_16-11-51.014868.ppm  event_16-12-27.214784.ppm
event_16-10-04.552574.ppm  event_16-10-39.014799.ppm  event_16-11-15.014852.ppm  event_16-11-51.114846.ppm  event_16-12-27.314788.ppm
event_16-10-04.652590.ppm  event_16-10-39.114795.ppm  event_16-11-15.114850.ppm  event_16-11-51.214850.ppm  event_16-12-27.414782.ppm
event_16-10-04.752584.ppm  event_16-10-39.114849.ppm  event_16-11-15.214862.ppm  event_16-11-51.314850.ppm  event_16-12-27.514790.ppm
event_16-10-04.852591.ppm  event_16-10-39.214874.ppm  event_16-11-15.314856.ppm  event_16-11-51.414856.ppm  event_16-12-27.614784.ppm
event_16-10-04.952604.ppm  event_16-10-39.314872.ppm  event_16-11-15.414848.ppm  event_16-11-51.514838.ppm  event_16-12-27.714794.ppm
event_16-10-05.052611.ppm  event_16-10-39.414877.ppm  event_16-11-15.514854.ppm  event_16-11-51.614840.ppm  event_16-12-27.814817.ppm
event_16-10-05.152617.ppm  event_16-10-39.514868.ppm  event_16-11-15.614877.ppm  event_16-11-51.714881.ppm  event_16-12-27.914779.ppm
event_16-10-05.252613.ppm  event_16-10-39.614863.ppm  event_16-11-15.714833.ppm  event_16-11-51.814834.ppm  event_16-12-28.014843.ppm
event_16-10-05.352618.ppm  event_16-10-39.714851.ppm  event_16-11-15.814851.ppm  event_16-11-51.914847.ppm  event_16-12-28.114800.ppm
event_16-10-05.452625.ppm  event_16-10-39.814855.ppm  event_16-11-15.914851.ppm  event_16-11-52.014856.ppm  event_16-12-28.214794.ppm
event_16-10-05.552622.ppm  event_16-10-39.914861.ppm  event_16-11-16.014844.ppm  event_16-11-52.114850.ppm  event_16-12-28.314804.ppm
event_16-10-05.652642.ppm  event_16-10-40.014992.ppm  event_16-11-16.114850.ppm  event_16-11-52.214847.ppm  event_16-12-28.414797.ppm
event_16-10-05.752647.ppm  event_16-10-40.214787.ppm  event_16-11-16.214846.ppm  event_16-11-52.314858.ppm  event_16-12-28.514791.ppm
event_16-10-05.852640.ppm  event_16-10-40.214855.ppm  event_16-11-16.314883.ppm  event_16-11-52.414838.ppm  event_16-12-28.614784.ppm
event_16-10-05.952646.ppm  event_16-10-40.314832.ppm  event_16-11-16.414837.ppm  event_16-11-52.514835.ppm  event_16-12-28.714793.ppm
event_16-10-06.052660.ppm  event_16-10-40.414830.ppm  event_16-11-16.514854.ppm  event_16-11-52.614848.ppm  event_16-12-28.814788.ppm
event_16-10-06.152662.ppm  event_16-10-40.515057.ppm  event_16-11-16.614847.ppm  event_16-11-52.714836.ppm  event_16-12-28.814960.ppm
event_16-10-06.252668.ppm  event_16-10-40.615028.ppm  event_16-11-16.714847.ppm  event_16-11-52.814832.ppm  event_16-12-29.014789.ppm
event_16-10-06.352671.ppm  event_16-10-40.714832.ppm  event_16-11-16.814849.ppm  event_16-11-52.914849.ppm  event_16-12-29.114818.ppm
event_16-10-06.452678.ppm  event_16-10-40.814859.ppm  event_16-11-16.914874.ppm  event_16-11-53.014850.ppm  event_16-12-29.214779.ppm
event_16-10-06.552696.ppm  event_16-10-40.914842.ppm  event_16-11-17.014838.ppm  event_16-11-53.114843.ppm  event_16-12-29.314789.ppm
event_16-10-06.652683.ppm  event_16-10-41.014849.ppm  event_16-11-17.114870.ppm  event_16-11-53.214857.ppm  event_16-12-29.414792.ppm
event_16-10-06.752689.ppm  event_16-10-41.114869.ppm  event_16-11-17.214842.ppm  event_16-11-53.314846.ppm  event_16-12-29.514783.ppm
event_16-10-06.852692.ppm  event_16-10-41.214850.ppm  event_16-11-17.314836.ppm  event_16-11-53.414833.ppm  event_16-12-29.614791.ppm
event_16-10-06.952702.ppm  event_16-10-41.314850.ppm  event_16-11-17.414878.ppm  event_16-11-53.514850.ppm  event_16-12-29.714802.ppm
event_16-10-07.052708.ppm  event_16-10-41.414857.ppm  event_16-11-17.514838.ppm  event_16-11-53.614842.ppm  event_16-12-29.814776.ppm
event_16-10-07.152731.ppm  event_16-10-41.514838.ppm  event_16-11-17.614861.ppm  event_16-11-53.714851.ppm  event_16-12-29.914791.ppm
event_16-10-07.252719.ppm  event_16-10-41.614882.ppm  event_16-11-17.714844.ppm  event_16-11-53.814871.ppm  event_16-12-30.014784.ppm
event_16-10-07.352724.ppm  event_16-10-41.714870.ppm  event_16-11-17.814841.ppm  event_16-11-53.914856.ppm  event_16-12-30.114791.ppm
event_16-10-07.452732.ppm  event_16-10-41.815025.ppm  event_16-11-17.914846.ppm  event_16-11-54.014836.ppm  event_16-12-30.214791.ppm
event_16-10-07.552738.ppm  event_16-10-41.914829.ppm  event_16-11-18.014844.ppm  event_16-11-54.114850.ppm  event_16-12-30.314786.ppm
event_16-10-07.584744.ppm  event_16-10-42.014851.ppm  event_16-11-18.114879.ppm  event_16-11-54.214844.ppm  event_16-12-30.414799.ppm
event_16-10-07.652757.ppm  event_16-10-42.114850.ppm  event_16-11-18.214837.ppm  event_16-11-54.314838.ppm  event_16-12-30.514796.ppm
event_16-10-07.720763.ppm  event_16-10-42.214857.ppm  event_16-11-18.314849.ppm  event_16-11-54.414843.ppm  event_16-12-30.614772.ppm
event_16-10-07.784748.ppm  event_16-10-42.314837.ppm  event_16-11-18.414843.ppm  event_16-11-54.514876.ppm  event_16-12-30.714793.ppm
event_16-10-07.852759.ppm  event_16-10-42.414852.ppm  event_16-11-18.514842.ppm  event_16-11-54.614828.ppm  event_16-12-30.814791.ppm
event_16-10-07.920772.ppm  event_16-10-42.514833.ppm  event_16-11-18.614855.ppm  event_16-11-54.714848.ppm  event_16-12-30.914783.ppm
event_16-10-07.984764.ppm  event_16-10-42.614853.ppm  event_16-11-18.714858.ppm  event_16-11-54.814839.ppm  event_16-12-31.014783.ppm
event_16-10-08.052788.ppm  event_16-10-42.714841.ppm  event_16-11-18.814837.ppm  event_16-11-54.914854.ppm  event_16-12-31.114791.ppm
event_16-10-08.120781.ppm  event_16-10-42.814846.ppm  event_16-11-18.914845.ppm  event_16-11-55.014858.ppm  event_16-12-31.214790.ppm
event_16-10-08.184773.ppm  event_16-10-42.914856.ppm  event_16-11-19.014831.ppm  event_16-11-55.114870.ppm  event_16-12-31.314811.ppm
event_16-10-08.252782.ppm  event_16-10-43.014845.ppm  event_16-11-19.114837.ppm  event_16-11-55.214831.ppm  event_16-12-31.414780.ppm
event_16-10-08.320798.ppm  event_16-10-43.114869.ppm  event_16-11-19.214851.ppm  event_16-11-55.314852.ppm  event_16-12-31.414989.ppm
event_16-10-08.384782.ppm  event_16-10-43.214864.ppm  event_16-11-19.314844.ppm  event_16-11-55.414841.ppm  event_16-12-31.514946.ppm
event_16-10-08.452801.ppm  event_16-10-43.314842.ppm  event_16-11-19.414851.ppm  event_16-11-55.514844.ppm  event_16-12-31.615072.ppm
event_16-10-08.520788.ppm  event_16-10-43.414847.ppm  event_16-11-19.514860.ppm  event_16-11-55.614852.ppm  event_16-12-31.715024.ppm
event_16-10-08.584801.ppm  event_16-10-43.614803.ppm  event_16-11-19.614851.ppm  event_16-11-55.714852.ppm  event_16-12-31.815032.ppm
event_16-10-08.652814.ppm  event_16-10-43.614854.ppm  event_16-11-19.714845.ppm  event_16-11-55.814887.ppm  event_16-12-31.915144.ppm
event_16-10-08.720809.ppm  event_16-10-43.714854.ppm  event_16-11-19.814843.ppm  event_16-11-55.914845.ppm  event_16-12-32.015001.ppm
event_16-10-08.784816.ppm  event_16-10-43.814865.ppm  event_16-11-19.914844.ppm  event_16-11-56.014847.ppm  event_16-12-32.114963.ppm
event_16-10-08.852821.ppm  event_16-10-43.914863.ppm  event_16-11-20.014857.ppm  event_16-11-56.114851.ppm  event_16-12-32.215114.ppm
event_16-10-08.920817.ppm  event_16-10-44.014905.ppm  event_16-11-20.114861.ppm  event_16-11-56.214875.ppm  event_16-12-32.315012.ppm
event_16-10-08.984827.ppm  event_16-10-44.114877.ppm  event_16-11-20.214840.ppm  event_16-11-56.314895.ppm  event_16-12-32.414972.ppm
event_16-10-09.052835.ppm  event_16-10-44.214886.ppm  event_16-11-20.314845.ppm  event_16-11-56.414847.ppm  event_16-12-32.515184.ppm
event_16-10-09.120831.ppm  event_16-10-44.314876.ppm  event_16-11-20.414863.ppm  event_16-11-56.514863.ppm  event_16-12-32.615013.ppm
event_16-10-09.184833.ppm  event_16-10-44.414896.ppm  event_16-11-20.514840.ppm  event_16-11-56.614849.ppm  event_16-12-32.714959.ppm
event_16-10-09.252836.ppm  event_16-10-44.514897.ppm  event_16-11-20.614845.ppm  event_16-11-56.714850.ppm  event_16-12-32.815007.ppm
event_16-10-09.320837.ppm  event_16-10-44.614911.ppm  event_16-11-20.714862.ppm  event_16-11-56.814863.ppm  event_16-12-32.915031.ppm
event_16-10-09.384844.ppm  event_16-10-44.714914.ppm  event_16-11-20.814865.ppm  event_16-11-56.914839.ppm  event_16-12-33.015017.ppm
event_16-10-09.452847.ppm  event_16-10-44.814845.ppm  event_16-11-20.914852.ppm  event_16-11-57.014851.ppm  event_16-12-33.114860.ppm
event_16-10-09.520856.ppm  event_16-10-44.914864.ppm  event_16-11-21.014855.ppm  event_16-11-57.114875.ppm  event_16-12-33.214835.ppm
event_16-10-09.584852.ppm  event_16-10-45.014870.ppm  event_16-11-21.114852.ppm  event_16-11-57.214849.ppm  event_16-12-33.314863.ppm
event_16-10-09.652934.ppm  event_16-10-45.114867.ppm  event_16-11-21.214875.ppm  event_16-11-57.314859.ppm  event_16-12-33.414839.ppm
event_16-10-09.720870.ppm  event_16-10-45.214868.ppm  event_16-11-21.314872.ppm  event_16-11-57.414863.ppm  event_16-12-33.514848.ppm
event_16-10-09.784867.ppm  event_16-10-45.314883.ppm  event_16-11-21.414850.ppm  event_16-11-57.514854.ppm  event_16-12-33.614836.ppm
event_16-10-09.852888.ppm  event_16-10-45.414882.ppm  event_16-11-21.514841.ppm  event_16-11-57.614879.ppm  event_16-12-33.714859.ppm
event_16-10-09.920879.ppm  event_16-10-45.614833.ppm  event_16-11-21.614848.ppm  event_16-11-57.714862.ppm  event_16-12-33.814867.ppm
event_16-10-09.984878.ppm  event_16-10-45.714838.ppm  event_16-11-21.714847.ppm  event_16-11-57.814880.ppm  event_16-12-34.014791.ppm
event_16-10-10.052883.ppm  event_16-10-45.714897.ppm  event_16-11-21.814868.ppm  event_16-11-57.914871.ppm  event_16-12-34.114789.ppm
event_16-10-10.120886.ppm  event_16-10-45.814906.ppm  event_16-11-21.914841.ppm  event_16-11-58.014886.ppm  event_16-12-34.214792.ppm
event_16-10-10.184888.ppm  event_16-10-45.914933.ppm  event_16-11-22.014889.ppm  event_16-11-58.114896.ppm  event_16-12-34.214845.ppm
event_16-10-10.252905.ppm  event_16-10-46.014925.ppm  event_16-11-22.114868.ppm  event_16-11-58.214905.ppm  event_16-12-34.314855.ppm
event_16-10-10.320891.ppm  event_16-10-46.114904.ppm  event_16-11-22.214877.ppm  event_16-11-58.314908.ppm  event_16-12-34.414886.ppm
event_16-10-10.384897.ppm  event_16-10-46.214929.ppm  event_16-11-22.314879.ppm  event_16-11-58.414905.ppm  event_16-12-34.514837.ppm
event_16-10-10.452916.ppm  event_16-10-46.314904.ppm  event_16-11-22.414836.ppm  event_16-11-58.514905.ppm  event_16-12-34.614832.ppm
event_16-10-10.520916.ppm  event_16-10-46.414902.ppm  event_16-11-22.514860.ppm  event_16-11-58.614906.ppm  event_16-12-34.714838.ppm
event_16-10-10.584910.ppm  event_16-10-46.514922.ppm  event_16-11-22.614862.ppm  event_16-11-58.714914.ppm  event_16-12-34.814830.ppm
event_16-10-10.652922.ppm  event_16-10-46.614912.ppm  event_16-11-22.714845.ppm  event_16-11-58.814907.ppm  event_16-12-34.914852.ppm
event_16-10-10.720929.ppm  event_16-10-46.714911.ppm  event_16-11-22.814836.ppm  event_16-11-58.914941.ppm  event_16-12-35.014856.ppm
event_16-10-10.784924.ppm  event_16-10-46.814931.ppm  event_16-11-22.914856.ppm  event_16-11-59.014899.ppm  event_16-12-35.114828.ppm
event_16-10-10.852936.ppm  event_16-10-46.914920.ppm  event_16-11-23.014869.ppm  event_16-11-59.114912.ppm  event_16-12-35.214822.ppm
event_16-10-10.920918.ppm  event_16-10-47.014924.ppm  event_16-11-23.114869.ppm  event_16-11-59.214921.ppm  event_16-12-35.315072.ppm
event_16-10-11.014848.ppm  event_16-10-47.114925.ppm  event_16-11-23.214901.ppm  event_16-11-59.314905.ppm  event_16-12-35.415066.ppm
event_16-10-11.114850.ppm  event_16-10-47.215054.ppm  event_16-11-23.314839.ppm  event_16-11-59.414917.ppm  event_16-12-35.515219.ppm
event_16-10-11.214861.ppm  event_16-10-47.315013.ppm  event_16-11-23.414847.ppm  event_16-11-59.514938.ppm  event_16-12-35.615031.ppm
event_16-10-11.314842.ppm  event_16-10-47.414922.ppm  event_16-11-23.514843.ppm  event_16-11-59.614899.ppm  event_16-12-35.714992.ppm
event_16-10-11.414856.ppm  event_16-10-47.514848.ppm  event_16-11-23.614899.ppm  event_16-11-59.714907.ppm  event_16-12-35.814952.ppm
event_16-10-11.514834.ppm  event_16-10-47.614846.ppm  event_16-11-23.714841.ppm  event_16-11-59.814919.ppm  event_16-12-36.014793.ppm
event_16-10-11.614851.ppm  event_16-10-47.714871.ppm  event_16-11-23.814880.ppm  event_16-11-59.914843.ppm  event_16-12-36.014854.ppm
event_16-10-11.714853.ppm  event_16-10-47.814835.ppm  event_16-11-23.914832.ppm  event_16-12-00.014849.ppm  event_16-12-36.114863.ppm
event_16-10-11.814858.ppm  event_16-10-47.914855.ppm  event_16-11-24.014835.ppm  event_16-12-00.114932.ppm  event_16-12-36.214843.ppm
event_16-10-11.914865.ppm  event_16-10-48.014846.ppm  event_16-11-24.114857.ppm  event_16-12-00.214928.ppm  event_16-12-36.314846.ppm
event_16-10-12.014853.ppm  event_16-10-48.114839.ppm  event_16-11-24.214845.ppm  event_16-12-00.314833.ppm  event_16-12-36.414835.ppm
event_16-10-12.114849.ppm  event_16-10-48.214879.ppm  event_16-11-24.314893.ppm  event_16-12-00.414857.ppm  event_16-12-36.514849.ppm
event_16-10-12.214848.ppm  event_16-10-48.314851.ppm  event_16-11-24.414856.ppm  event_16-12-00.514842.ppm  event_16-12-36.614877.ppm
event_16-10-12.314857.ppm  event_16-10-48.414835.ppm  event_16-11-24.514846.ppm  event_16-12-00.614849.ppm  event_16-12-36.714833.ppm
event_16-10-12.414869.ppm  event_16-10-48.514841.ppm  event_16-11-24.614844.ppm  event_16-12-00.714860.ppm  event_16-12-36.814837.ppm
event_16-10-12.514850.ppm  event_16-10-48.614852.ppm  event_16-11-24.714861.ppm  event_16-12-00.814850.ppm  event_16-12-36.914857.ppm
event_16-10-12.614857.ppm  event_16-10-48.714846.ppm  event_16-11-24.814837.ppm  event_16-12-00.914841.ppm  event_16-12-37.014836.ppm
event_16-10-12.714850.ppm  event_16-10-48.814858.ppm  event_16-11-24.914837.ppm  event_16-12-01.014854.ppm  event_16-12-37.114864.ppm
event_16-10-12.814845.ppm  event_16-10-48.914888.ppm  event_16-11-25.014865.ppm  event_16-12-01.114855.ppm  event_16-12-37.214873.ppm
event_16-10-12.914855.ppm  event_16-10-49.014843.ppm  event_16-11-25.114831.ppm  event_16-12-01.214844.ppm  event_16-12-37.314825.ppm
event_16-10-13.014863.ppm  event_16-10-49.114845.ppm  event_16-11-25.314797.ppm  event_16-12-01.314856.ppm  event_16-12-37.414860.ppm
event_16-10-13.114845.ppm  event_16-10-49.214852.ppm  event_16-11-25.314852.ppm  event_16-12-01.414838.ppm  event_16-12-37.514844.ppm
event_16-10-13.214855.ppm  event_16-10-49.314843.ppm  event_16-11-25.414833.ppm  event_16-12-01.514861.ppm  event_16-12-37.614859.ppm
event_16-10-13.314850.ppm  event_16-10-49.414853.ppm  event_16-11-25.514858.ppm  event_16-12-01.614833.ppm  event_16-12-37.714841.ppm
event_16-10-13.414852.ppm  event_16-10-49.614798.ppm  event_16-11-25.614861.ppm  event_16-12-01.714848.ppm  event_16-12-37.814827.ppm
event_16-10-13.514864.ppm  event_16-10-49.614850.ppm  event_16-11-25.714845.ppm  event_16-12-01.814839.ppm  event_16-12-37.914835.ppm
event_16-10-13.614847.ppm  event_16-10-49.714839.ppm  event_16-11-25.814840.ppm  event_16-12-01.914848.ppm  event_16-12-38.014843.ppm
event_16-10-13.714844.ppm  event_16-10-49.814849.ppm  event_16-11-25.914843.ppm  event_16-12-02.014845.ppm  event_16-12-38.114842.ppm
event_16-10-13.814847.ppm  event_16-10-49.914851.ppm  event_16-11-26.014845.ppm  event_16-12-02.114861.ppm  event_16-12-38.214850.ppm
event_16-10-13.914843.ppm  event_16-10-50.114800.ppm  event_16-11-26.114848.ppm  event_16-12-02.214829.ppm  event_16-12-38.314862.ppm
event_16-10-14.014856.ppm  event_16-10-50.114858.ppm  event_16-11-26.214872.ppm  event_16-12-02.314844.ppm  event_16-12-38.414828.ppm
event_16-10-14.114859.ppm  event_16-10-50.214834.ppm  event_16-11-26.314870.ppm  event_16-12-02.414846.ppm  event_16-12-38.514845.ppm
event_16-10-14.214847.ppm  event_16-10-50.314843.ppm  event_16-11-26.414846.ppm  event_16-12-02.514864.ppm  event_16-12-38.614847.ppm
event_16-10-14.314848.ppm  event_16-10-50.414854.ppm  event_16-11-26.514847.ppm  event_16-12-02.617042.ppm  event_16-12-38.714838.ppm
event_16-10-14.414848.ppm  event_16-10-50.514863.ppm  event_16-11-26.614855.ppm  event_16-12-02.714857.ppm  event_16-12-38.814848.ppm
event_16-10-14.514833.ppm  event_16-10-50.614863.ppm  event_16-11-26.714837.ppm  event_16-12-02.814852.ppm  event_16-12-38.914853.ppm
event_16-10-14.614839.ppm  event_16-10-50.714858.ppm  event_16-11-26.814853.ppm  event_16-12-02.914844.ppm  event_16-12-39.014831.ppm
event_16-10-14.714851.ppm  event_16-10-50.814855.ppm  event_16-11-26.916177.ppm  event_16-12-03.014836.ppm  event_16-12-39.114847.ppm
event_16-10-14.814849.ppm  event_16-10-50.914840.ppm  event_16-11-27.014855.ppm  event_16-12-03.114870.ppm  event_16-12-39.214865.ppm
event_16-10-14.914841.ppm  event_16-10-51.014849.ppm  event_16-11-27.114869.ppm  event_16-12-03.214837.ppm  event_16-12-39.314854.ppm
event_16-10-15.014840.ppm  event_16-10-51.114852.ppm  event_16-11-27.214852.ppm  event_16-12-03.314868.ppm  event_16-12-39.414849.ppm
event_16-10-15.114835.ppm  event_16-10-51.215289.ppm  event_16-11-27.314863.ppm  event_16-12-03.414832.ppm  event_16-12-39.514854.ppm
event_16-10-15.214836.ppm  event_16-10-51.314844.ppm  event_16-11-27.414907.ppm  event_16-12-03.514847.ppm  event_16-12-39.614833.ppm
event_16-10-15.314847.ppm  event_16-10-51.414859.ppm  event_16-11-27.514866.ppm  event_16-12-03.614837.ppm  event_16-12-39.714844.ppm
event_16-10-15.414853.ppm  event_16-10-51.514843.ppm  event_16-11-27.614848.ppm  event_16-12-03.714850.ppm  event_16-12-39.814852.ppm
event_16-10-15.514845.ppm  event_16-10-51.614854.ppm  event_16-11-27.714859.ppm  event_16-12-03.814857.ppm  event_16-12-39.914834.ppm
event_16-10-15.614841.ppm  event_16-10-51.714934.ppm  event_16-11-27.914792.ppm  event_16-12-03.914856.ppm  event_16-12-40.014852.ppm
event_16-10-15.714829.ppm  event_16-10-51.814865.ppm  event_16-11-27.914854.ppm  event_16-12-04.014845.ppm  event_16-12-40.114854.ppm
event_16-10-15.814840.ppm  event_16-10-51.914854.ppm  event_16-11-28.014856.ppm  event_16-12-04.114841.ppm  event_16-12-40.214848.ppm
event_16-10-15.914866.ppm  event_16-10-52.014841.ppm  event_16-11-28.114892.ppm  event_16-12-04.214837.ppm  event_16-12-40.314864.ppm
event_16-10-16.014845.ppm  event_16-10-52.114860.ppm  event_16-11-28.214838.ppm  event_16-12-04.314852.ppm  event_16-12-40.414827.ppm
event_16-10-16.114843.ppm  event_16-10-52.214847.ppm  event_16-11-28.314845.ppm  event_16-12-04.414847.ppm  event_16-12-40.514840.ppm
event_16-10-16.214848.ppm  event_16-10-52.314840.ppm  event_16-11-28.414835.ppm  event_16-12-04.514850.ppm  event_16-12-40.614851.ppm
event_16-10-16.314849.ppm  event_16-10-52.414874.ppm  event_16-11-28.514840.ppm  event_16-12-04.614849.ppm  event_16-12-40.714849.ppm
event_16-10-16.414844.ppm  event_16-10-52.514841.ppm  event_16-11-28.614857.ppm  event_16-12-04.714839.ppm  event_16-12-40.814863.ppm
event_16-10-16.514853.ppm  event_16-10-52.614864.ppm  event_16-11-28.714865.ppm  event_16-12-04.814844.ppm  event_16-12-40.914859.ppm
event_16-10-16.614855.ppm  event_16-10-52.714846.ppm  event_16-11-28.814855.ppm  event_16-12-04.914844.ppm  event_16-12-41.014837.ppm
event_16-10-16.714841.ppm  event_16-10-52.814866.ppm  event_16-11-28.914843.ppm  event_16-12-05.014841.ppm  event_16-12-41.114816.ppm
event_16-10-16.814851.ppm  event_16-10-52.914856.ppm  event_16-11-29.014834.ppm  event_16-12-05.114841.ppm  event_16-12-41.214857.ppm
event_16-10-16.914859.ppm  event_16-10-53.014855.ppm  event_16-11-29.114836.ppm  event_16-12-05.214864.ppm  event_16-12-41.314839.ppm
event_16-10-17.014847.ppm  event_16-10-53.114871.ppm  event_16-11-29.214859.ppm  event_16-12-05.314830.ppm  event_16-12-41.414864.ppm
event_16-10-17.114859.ppm  event_16-10-53.214857.ppm  event_16-11-29.314850.ppm  event_16-12-05.414844.ppm  event_16-12-41.514860.ppm
event_16-10-17.214853.ppm  event_16-10-53.314838.ppm  event_16-11-29.414865.ppm  event_16-12-05.514865.ppm  event_16-12-41.614847.ppm
event_16-10-17.314843.ppm  event_16-10-53.414849.ppm  event_16-11-29.514867.ppm  event_16-12-05.614837.ppm  event_16-12-41.714846.ppm
event_16-10-17.414848.ppm  event_16-10-53.514855.ppm  event_16-11-29.614863.ppm  event_16-12-05.714852.ppm  event_16-12-41.814849.ppm
event_16-10-17.514841.ppm  event_16-10-53.614873.ppm  event_16-11-29.714848.ppm  event_16-12-05.814880.ppm  event_16-12-41.914847.ppm
event_16-10-17.614872.ppm  event_16-10-53.714857.ppm  event_16-11-29.814862.ppm  event_16-12-05.914835.ppm  event_16-12-42.014848.ppm
event_16-10-17.714832.ppm  event_16-10-53.814847.ppm  event_16-11-29.914864.ppm  event_16-12-06.014843.ppm  event_16-12-42.114850.ppm
event_16-10-17.814871.ppm  event_16-10-53.914851.ppm  event_16-11-30.014856.ppm  event_16-12-06.114870.ppm  event_16-12-42.214863.ppm
event_16-10-17.914844.ppm  event_16-10-54.014851.ppm  event_16-11-30.114858.ppm  event_16-12-06.214840.ppm  event_16-12-42.314870.ppm
event_16-10-18.014854.ppm  event_16-10-54.114858.ppm  event_16-11-30.214850.ppm  event_16-12-06.314843.ppm  event_16-12-42.414949.ppm
event_16-10-18.114850.ppm  event_16-10-54.214872.ppm  event_16-11-30.314852.ppm  event_16-12-06.414849.ppm  event_16-12-42.514865.ppm
event_16-10-18.214842.ppm  event_16-10-54.314881.ppm  event_16-11-30.414863.ppm  event_16-12-06.514885.ppm  event_16-12-42.614837.ppm
event_16-10-18.314867.ppm  event_16-10-54.414855.ppm  event_16-11-30.514882.ppm  event_16-12-06.614831.ppm  event_16-12-42.714838.ppm
event_16-10-18.414844.ppm  event_16-10-54.514854.ppm  event_16-11-30.614847.ppm  event_16-12-06.714861.ppm  event_16-12-42.814891.ppm
event_16-10-18.514850.ppm  event_16-10-54.614859.ppm  event_16-11-30.714863.ppm  event_16-12-06.814837.ppm  event_16-12-42.914834.ppm
event_16-10-18.614862.ppm  event_16-10-54.714861.ppm  event_16-11-30.814849.ppm  event_16-12-06.914831.ppm  event_16-12-43.014823.ppm
event_16-10-18.714846.ppm  event_16-10-54.814832.ppm  event_16-11-30.914848.ppm  event_16-12-07.014863.ppm  event_16-12-43.114864.ppm
event_16-10-18.814845.ppm  event_16-10-54.914857.ppm  event_16-11-31.014871.ppm  event_16-12-07.114859.ppm  event_16-12-43.214849.ppm
event_16-10-18.914877.ppm  event_16-10-55.014887.ppm  event_16-11-31.114860.ppm  event_16-12-07.214846.ppm  event_16-12-43.314858.ppm
event_16-10-19.014844.ppm  event_16-10-55.114852.ppm  event_16-11-31.214866.ppm  event_16-12-07.314854.ppm  event_16-12-43.414847.ppm
event_16-10-19.114852.ppm  event_16-10-55.214873.ppm  event_16-11-31.314876.ppm  event_16-12-07.414838.ppm  event_16-12-43.514827.ppm
event_16-10-19.214854.ppm  event_16-10-55.314861.ppm  event_16-11-31.414851.ppm  event_16-12-07.514838.ppm  event_16-12-43.614838.ppm
event_16-10-19.314851.ppm  event_16-10-55.414871.ppm  event_16-11-31.514856.ppm  event_16-12-07.614896.ppm  event_16-12-43.714859.ppm
event_16-10-19.414856.ppm  event_16-10-55.514868.ppm  event_16-11-31.614864.ppm  event_16-12-07.714856.ppm  event_16-12-43.814852.ppm
event_16-10-19.514867.ppm  event_16-10-55.614856.ppm  event_16-11-31.714861.ppm  event_16-12-07.814847.ppm  event_16-12-43.914836.ppm
event_16-10-19.614851.ppm  event_16-10-55.714843.ppm  event_16-11-31.814866.ppm  event_16-12-07.914845.ppm  event_16-12-44.014855.ppm
event_16-10-19.714852.ppm  event_16-10-55.814858.ppm  event_16-11-31.914863.ppm  event_16-12-08.014839.ppm  event_16-12-44.114848.ppm
event_16-10-19.814855.ppm  event_16-10-55.914856.ppm  event_16-11-32.014864.ppm  event_16-12-08.114850.ppm  event_16-12-44.214868.ppm
event_16-10-19.914849.ppm  event_16-10-56.014887.ppm  event_16-11-32.114857.ppm  event_16-12-08.214871.ppm  event_16-12-44.314839.ppm
event_16-10-20.014837.ppm  event_16-10-56.114863.ppm  event_16-11-32.214863.ppm  event_16-12-08.314845.ppm  event_16-12-44.414848.ppm
event_16-10-20.114878.ppm  event_16-10-56.214862.ppm  event_16-11-32.314848.ppm  event_16-12-08.414833.ppm  event_16-12-44.514894.ppm
event_16-10-20.214839.ppm  event_16-10-56.314853.ppm  event_16-11-32.414850.ppm  event_16-12-08.514859.ppm  event_16-12-44.614840.ppm
event_16-10-20.314844.ppm  event_16-10-56.414852.ppm  event_16-11-32.514875.ppm  event_16-12-08.614838.ppm  event_16-12-44.714846.ppm
event_16-10-20.414848.ppm  event_16-10-56.514856.ppm  event_16-11-32.614836.ppm  event_16-12-08.714836.ppm  event_16-12-44.814844.ppm
event_16-10-20.514841.ppm  event_16-10-56.614853.ppm  event_16-11-32.714869.ppm  event_16-12-08.814860.ppm  event_16-12-44.914849.ppm
event_16-10-20.614839.ppm  event_16-10-56.814785.ppm  event_16-11-32.814862.ppm  event_16-12-08.914856.ppm  event_16-12-45.014830.ppm
event_16-10-20.714851.ppm  event_16-10-56.814831.ppm  event_16-11-32.914871.ppm  event_16-12-09.014828.ppm  event_16-12-45.114852.ppm
event_16-10-20.814861.ppm  event_16-10-56.914834.ppm  event_16-11-33.014856.ppm  event_16-12-09.114855.ppm  event_16-12-45.214852.ppm
event_16-10-20.914840.ppm  event_16-10-57.014857.ppm  event_16-11-33.214796.ppm  event_16-12-09.214854.ppm  event_16-12-45.314846.ppm
event_16-10-21.014864.ppm  event_16-10-57.114835.ppm  event_16-11-33.214850.ppm  event_16-12-09.314842.ppm  event_16-12-45.414871.ppm
event_16-10-21.114861.ppm  event_16-10-57.214879.ppm  event_16-11-33.314846.ppm  event_16-12-09.414861.ppm  event_16-12-45.514845.ppm
event_16-10-21.214844.ppm  event_16-10-57.314838.ppm  event_16-11-33.414855.ppm  event_16-12-09.514844.ppm  event_16-12-45.614831.ppm
event_16-10-21.314864.ppm  event_16-10-57.414843.ppm  event_16-11-33.514851.ppm  event_16-12-09.714806.ppm  event_16-12-45.714858.ppm
event_16-10-21.414850.ppm  event_16-10-57.514831.ppm  event_16-11-33.615020.ppm  event_16-12-09.714866.ppm  event_16-12-45.814861.ppm
event_16-10-21.514849.ppm  event_16-10-57.614851.ppm  event_16-11-33.714866.ppm  event_16-12-09.814852.ppm  event_16-12-45.914852.ppm
event_16-10-21.614850.ppm  event_16-10-57.714859.ppm  event_16-11-33.814867.ppm  event_16-12-09.914846.ppm  event_16-12-46.014860.ppm
event_16-10-21.714847.ppm  event_16-10-57.814865.ppm  event_16-11-33.914845.ppm  event_16-12-10.014864.ppm  event_16-12-46.114845.ppm
event_16-10-21.814855.ppm  event_16-10-57.914853.ppm  event_16-11-34.014861.ppm  event_16-12-10.114853.ppm  event_16-12-46.214851.ppm
event_16-10-21.914864.ppm  event_16-10-58.014841.ppm  event_16-11-34.114866.ppm  event_16-12-10.214894.ppm  event_16-12-46.314847.ppm
event_16-10-22.014838.ppm  event_16-10-58.114843.ppm  event_16-11-34.214870.ppm  event_16-12-10.314878.ppm  event_16-12-46.414858.ppm
event_16-10-22.114842.ppm  event_16-10-58.214838.ppm  event_16-11-34.314861.ppm  event_16-12-10.414851.ppm  event_16-12-46.514843.ppm
event_16-10-22.214861.ppm  event_16-10-58.314843.ppm  event_16-11-34.414852.ppm  event_16-12-10.514853.ppm  event_16-12-46.614847.ppm
event_16-10-22.314846.ppm  event_16-10-58.414914.ppm  event_16-11-34.514854.ppm  event_16-12-10.614863.ppm  event_16-12-46.714855.ppm
event_16-10-22.414839.ppm  event_16-10-58.514847.ppm  event_16-11-34.614850.ppm  event_16-12-10.714849.ppm  event_16-12-46.814886.ppm
event_16-10-22.514860.ppm  event_16-10-58.614845.ppm  event_16-11-34.714867.ppm  event_16-12-10.814849.ppm  event_16-12-46.914842.ppm
event_16-10-22.614839.ppm  event_16-10-58.714834.ppm  event_16-11-34.814899.ppm  event_16-12-10.914865.ppm  event_16-12-47.014840.ppm
event_16-10-22.814806.ppm  event_16-10-58.814865.ppm  event_16-11-34.914858.ppm  event_16-12-11.014819.ppm  event_16-12-47.114843.ppm
event_16-10-22.814870.ppm  event_16-10-58.914865.ppm  event_16-11-35.014856.ppm  event_16-12-11.114847.ppm  event_16-12-47.214844.ppm
event_16-10-22.914853.ppm  event_16-10-59.014827.ppm  event_16-11-35.114855.ppm  event_16-12-11.214861.ppm  event_16-12-47.315565.ppm
event_16-10-23.014857.ppm  event_16-10-59.114853.ppm  event_16-11-35.214863.ppm  event_16-12-11.315323.ppm  event_16-12-47.414831.ppm
event_16-10-23.114853.ppm  event_16-10-59.214836.ppm  event_16-11-35.314848.ppm  event_16-12-11.414881.ppm  event_16-12-47.514831.ppm
event_16-10-23.314803.ppm  event_16-10-59.314851.ppm  event_16-11-35.414876.ppm  event_16-12-11.515069.ppm  event_16-12-47.614856.ppm
event_16-10-23.314855.ppm  event_16-10-59.414847.ppm  event_16-11-35.514854.ppm  event_16-12-11.614961.ppm  event_16-12-47.714857.ppm
event_16-10-23.414855.ppm  event_16-10-59.514837.ppm  event_16-11-35.614856.ppm  event_16-12-11.715255.ppm  event_16-12-47.814846.ppm
event_16-10-23.515079.ppm  event_16-10-59.614866.ppm  event_16-11-35.714856.ppm  event_16-12-11.815132.ppm  event_16-12-47.914861.ppm
event_16-10-23.614881.ppm  event_16-10-59.714851.ppm  event_16-11-35.814851.ppm  event_16-12-11.914897.ppm  event_16-12-48.014831.ppm
event_16-10-23.715121.ppm  event_16-10-59.814832.ppm  event_16-11-35.914858.ppm  event_16-12-12.014834.ppm  event_16-12-48.114863.ppm
event_16-10-23.815098.ppm  event_16-10-59.914836.ppm  event_16-11-36.014856.ppm  event_16-12-12.114866.ppm  event_16-12-48.214867.ppm
event_16-10-23.914844.ppm  event_16-11-00.014846.ppm  event_16-11-36.114859.ppm  event_16-12-12.214908.ppm  event_16-12-48.314832.ppm
event_16-10-24.014866.ppm  event_16-11-00.114851.ppm  event_16-11-36.214845.ppm  event_16-12-12.414796.ppm  event_16-12-48.414856.ppm
event_16-10-24.114859.ppm  event_16-11-00.214845.ppm  event_16-11-36.314855.ppm  event_16-12-12.414852.ppm  event_16-12-48.514854.ppm
event_16-10-24.214857.ppm  event_16-11-00.314872.ppm  event_16-11-36.414845.ppm  event_16-12-12.514846.ppm  event_16-12-48.614837.ppm
event_16-10-24.314862.ppm  event_16-11-00.414826.ppm  event_16-11-36.514849.ppm  event_16-12-12.614839.ppm  event_16-12-48.714881.ppm
event_16-10-24.414853.ppm  event_16-11-00.514847.ppm  event_16-11-36.614851.ppm  event_16-12-12.714866.ppm  event_16-12-48.814833.ppm
event_16-10-24.514849.ppm  event_16-11-00.614840.ppm  event_16-11-36.714889.ppm  event_16-12-12.814856.ppm  event_16-12-48.914859.ppm
event_16-10-24.614864.ppm  event_16-11-00.714824.ppm  event_16-11-36.814843.ppm  event_16-12-12.914831.ppm  event_16-12-49.014844.ppm
event_16-10-24.714880.ppm  event_16-11-00.814872.ppm  event_16-11-36.914859.ppm  event_16-12-13.014860.ppm  event_16-12-49.114848.ppm
event_16-10-24.814852.ppm  event_16-11-00.914841.ppm  event_16-11-37.014862.ppm  event_16-12-13.114847.ppm  event_16-12-49.214860.ppm
event_16-10-24.914885.ppm  event_16-11-01.014846.ppm  event_16-11-37.114848.ppm  event_16-12-13.214839.ppm  event_16-12-49.314849.ppm
event_16-10-25.014850.ppm  event_16-11-01.114829.ppm  event_16-11-37.214875.ppm  event_16-12-13.314851.ppm  event_16-12-49.414835.ppm
event_16-10-25.114846.ppm  event_16-11-01.214852.ppm  event_16-11-37.414793.ppm  event_16-12-13.414832.ppm  event_16-12-49.514847.ppm
event_16-10-25.214857.ppm  event_16-11-01.314886.ppm  event_16-11-37.414845.ppm  event_16-12-13.514843.ppm  event_16-12-49.614844.ppm
event_16-10-25.314852.ppm  event_16-11-01.414833.ppm  event_16-11-37.514846.ppm  event_16-12-13.614870.ppm  event_16-12-49.714851.ppm
event_16-10-25.414843.ppm  event_16-11-01.514852.ppm  event_16-11-37.614858.ppm  event_16-12-13.714829.ppm  event_16-12-49.814849.ppm
event_16-10-25.514851.ppm  event_16-11-01.614843.ppm  event_16-11-37.714871.ppm  event_16-12-13.814837.ppm  event_16-12-49.914838.ppm
event_16-10-25.614865.ppm  event_16-11-01.714832.ppm  event_16-11-37.914805.ppm  event_16-12-13.914844.ppm  event_16-12-50.014861.ppm
event_16-10-25.714847.ppm  event_16-11-01.814851.ppm  event_16-11-37.914869.ppm  event_16-12-14.015017.ppm  event_16-12-50.114848.ppm
event_16-10-25.814863.ppm  event_16-11-01.914838.ppm  event_16-11-38.014860.ppm  event_16-12-14.114874.ppm  event_16-12-50.214825.ppm
event_16-10-25.914838.ppm  event_16-11-02.014851.ppm  event_16-11-38.114856.ppm  event_16-12-14.214842.ppm  event_16-12-50.314860.ppm
event_16-10-26.014832.ppm  event_16-11-02.114864.ppm  event_16-11-38.214868.ppm  event_16-12-14.314849.ppm  event_16-12-50.414839.ppm
event_16-10-26.114866.ppm  event_16-11-02.214844.ppm  event_16-11-38.314855.ppm  event_16-12-14.414837.ppm  event_16-12-50.514846.ppm
event_16-10-26.214846.ppm  event_16-11-02.314822.ppm  event_16-11-38.414851.ppm  event_16-12-14.514850.ppm  event_16-12-50.614862.ppm
event_16-10-26.314846.ppm  event_16-11-02.414840.ppm  event_16-11-38.514882.ppm  event_16-12-14.614844.ppm  event_16-12-50.714816.ppm
event_16-10-26.414848.ppm  event_16-11-02.514841.ppm  event_16-11-38.614864.ppm  event_16-12-14.714843.ppm  event_16-12-50.814827.ppm
event_16-10-26.514851.ppm  event_16-11-02.614853.ppm  event_16-11-38.714869.ppm  event_16-12-14.814838.ppm  event_16-12-50.914857.ppm
event_16-10-26.614836.ppm  event_16-11-02.714849.ppm  event_16-11-38.814873.ppm  event_16-12-14.914898.ppm  event_16-12-51.014835.ppm
event_16-10-26.714858.ppm  event_16-11-02.814829.ppm  event_16-11-38.914853.ppm  event_16-12-15.014841.ppm  event_16-12-51.114852.ppm
event_16-10-26.814892.ppm  event_16-11-02.914839.ppm  event_16-11-39.014855.ppm  event_16-12-15.114855.ppm  event_16-12-51.214875.ppm
event_16-10-26.914844.ppm  event_16-11-03.014847.ppm  event_16-11-39.114895.ppm  event_16-12-15.214843.ppm  event_16-12-51.314834.ppm
event_16-10-27.014865.ppm  event_16-11-03.114841.ppm  event_16-11-39.214846.ppm  event_16-12-15.314840.ppm  event_16-12-51.414819.ppm
event_16-10-27.114852.ppm  event_16-11-03.214849.ppm  event_16-11-39.314858.ppm  event_16-12-15.414897.ppm  event_16-12-51.514857.ppm
event_16-10-27.214849.ppm  event_16-11-03.314845.ppm  event_16-11-39.414861.ppm  event_16-12-15.514839.ppm  event_16-12-51.714800.ppm
event_16-10-27.314871.ppm  event_16-11-03.414836.ppm  event_16-11-39.514858.ppm  event_16-12-15.614843.ppm  event_16-12-51.714854.ppm
event_16-10-27.414845.ppm  event_16-11-03.514838.ppm  event_16-11-39.614899.ppm  event_16-12-15.714845.ppm  event_16-12-51.814865.ppm
event_16-10-27.514840.ppm  event_16-11-03.614844.ppm  event_16-11-39.714864.ppm  event_16-12-15.814846.ppm  event_16-12-51.914828.ppm
event_16-10-27.614852.ppm  event_16-11-03.714834.ppm  event_16-11-39.814846.ppm  event_16-12-15.914867.ppm  event_16-12-52.014854.ppm
event_16-10-27.714869.ppm  event_16-11-03.814861.ppm  event_16-11-39.914845.ppm  event_16-12-16.014870.ppm  event_16-12-52.114856.ppm
event_16-10-27.814866.ppm  event_16-11-03.914849.ppm  event_16-11-40.014859.ppm  event_16-12-16.114843.ppm  event_16-12-52.214841.ppm
event_16-10-27.914857.ppm  event_16-11-04.014834.ppm  event_16-11-40.114848.ppm  event_16-12-16.214838.ppm  event_16-12-52.314857.ppm
event_16-10-28.014863.ppm  event_16-11-04.114853.ppm  event_16-11-40.214843.ppm  event_16-12-16.314871.ppm  event_16-12-52.414868.ppm
event_16-10-28.114866.ppm  event_16-11-04.214842.ppm  event_16-11-40.314860.ppm  event_16-12-16.414842.ppm  event_16-12-52.514835.ppm
event_16-10-28.214856.ppm  event_16-11-04.314854.ppm  event_16-11-40.414877.ppm  event_16-12-16.514853.ppm  event_16-12-52.614825.ppm
event_16-10-28.314853.ppm  event_16-11-04.414859.ppm  event_16-11-40.514850.ppm  event_16-12-16.614857.ppm  event_16-12-52.714860.ppm
event_16-10-28.414843.ppm  event_16-11-04.514837.ppm  event_16-11-40.614850.ppm  event_16-12-16.714852.ppm  event_16-12-52.814851.ppm
event_16-10-28.514866.ppm  event_16-11-04.614844.ppm  event_16-11-40.714847.ppm  event_16-12-16.814859.ppm  event_16-12-52.914842.ppm
event_16-10-28.614865.ppm  event_16-11-04.714840.ppm  event_16-11-40.814842.ppm  event_16-12-16.914894.ppm  event_16-12-53.014859.ppm
event_16-10-28.714854.ppm  event_16-11-04.814842.ppm  event_16-11-40.914857.ppm  event_16-12-17.014834.ppm  event_16-12-53.114852.ppm
event_16-10-28.814849.ppm  event_16-11-04.914836.ppm  event_16-11-41.014877.ppm  event_16-12-17.114859.ppm  event_16-12-53.214849.ppm
event_16-10-28.914857.ppm  event_16-11-05.014840.ppm  event_16-11-41.114833.ppm  event_16-12-17.214874.ppm  event_16-12-53.315087.ppm
event_16-10-29.014855.ppm  event_16-11-05.114858.ppm  event_16-11-41.214858.ppm  event_16-12-17.314907.ppm  event_16-12-53.414861.ppm
event_16-10-29.114855.ppm  event_16-11-05.214832.ppm  event_16-11-41.314833.ppm  event_16-12-17.414875.ppm  event_16-12-53.514826.ppm
event_16-10-29.214855.ppm  event_16-11-05.314829.ppm  event_16-11-41.414847.ppm  event_16-12-17.514845.ppm  event_16-12-53.614859.ppm
event_16-10-29.314846.ppm  event_16-11-05.414845.ppm  event_16-11-41.514857.ppm  event_16-12-17.614845.ppm  event_16-12-53.714849.ppm
event_16-10-29.414882.ppm  event_16-11-05.514844.ppm  event_16-11-41.614849.ppm  event_16-12-17.714835.ppm  event_16-12-53.814874.ppm
event_16-10-29.514882.ppm  event_16-11-05.614838.ppm  event_16-11-41.714880.ppm  event_16-12-17.814860.ppm  event_16-12-53.914850.ppm
event_16-10-29.614847.ppm  event_16-11-05.714840.ppm  event_16-11-41.814844.ppm  event_16-12-17.914853.ppm  event_16-12-54.014822.ppm
event_16-10-29.714862.ppm  event_16-11-05.814825.ppm  event_16-11-41.914849.ppm  event_16-12-18.014862.ppm  event_16-12-54.114857.ppm
event_16-10-29.814860.ppm  event_16-11-05.914826.ppm  event_16-11-42.014871.ppm  event_16-12-18.114857.ppm  event_16-12-54.214864.ppm
event_16-10-29.914844.ppm  event_16-11-06.014853.ppm  event_16-11-42.114850.ppm  event_16-12-18.214846.ppm  event_16-12-54.314869.ppm
event_16-10-30.014853.ppm  event_16-11-06.114875.ppm  event_16-11-42.214843.ppm  event_16-12-18.314842.ppm  event_16-12-54.414856.ppm
event_16-10-30.114849.ppm  event_16-11-06.214840.ppm  event_16-11-42.314867.ppm  event_16-12-18.414849.ppm  event_16-12-54.514847.ppm
event_16-10-30.214838.ppm  event_16-11-06.314847.ppm  event_16-11-42.414851.ppm  event_16-12-18.614796.ppm  event_16-12-54.614859.ppm
event_16-10-30.314857.ppm  event_16-11-06.414835.ppm  event_16-11-42.514838.ppm  event_16-12-18.614844.ppm  event_16-12-54.714839.ppm
event_16-10-30.414859.ppm  event_16-11-06.514836.ppm  event_16-11-42.614838.ppm  event_16-12-18.714872.ppm  event_16-12-54.814856.ppm
event_16-10-30.514858.ppm  event_16-11-06.614881.ppm  event_16-11-42.714847.ppm  event_16-12-18.814862.ppm  event_16-12-54.914835.ppm
event_16-10-30.614849.ppm  event_16-11-06.714831.ppm  event_16-11-42.814856.ppm  event_16-12-18.914844.ppm  event_16-12-55.014853.ppm
event_16-10-30.714847.ppm  event_16-11-06.814839.ppm  event_16-11-42.914898.ppm  event_16-12-19.014854.ppm  event_16-12-55.114852.ppm
event_16-10-30.814836.ppm  event_16-11-06.914836.ppm  event_16-11-43.014849.ppm  event_16-12-19.114838.ppm  event_16-12-55.214902.ppm
event_16-10-30.914860.ppm  event_16-11-07.014849.ppm  event_16-11-43.114847.ppm  event_16-12-19.214857.ppm  event_16-12-55.314843.ppm
event_16-10-31.014867.ppm  event_16-11-07.114831.ppm  event_16-11-43.214842.ppm  event_16-12-19.314870.ppm  event_16-12-55.414844.ppm
event_16-10-31.114849.ppm  event_16-11-07.214852.ppm  event_16-11-43.314854.ppm  event_16-12-19.414846.ppm  event_16-12-55.514826.ppm
event_16-10-31.214863.ppm  event_16-11-07.314881.ppm  event_16-11-43.414862.ppm  event_16-12-19.514844.ppm  event_16-12-55.614837.ppm
event_16-10-31.314841.ppm  event_16-11-07.414840.ppm  event_16-11-43.514887.ppm  event_16-12-19.614841.ppm  event_16-12-55.714866.ppm
event_16-10-31.414841.ppm  event_16-11-07.514862.ppm  event_16-11-43.614855.ppm  event_16-12-19.714849.ppm  event_16-12-55.814861.ppm
event_16-10-31.514897.ppm  event_16-11-07.614831.ppm  event_16-11-43.714862.ppm  event_16-12-19.814841.ppm  event_16-12-55.914832.ppm
event_16-10-31.614880.ppm  event_16-11-07.714830.ppm  event_16-11-43.814851.ppm  event_16-12-19.914853.ppm  event_16-12-56.014829.ppm
event_16-10-31.714845.ppm  event_16-11-07.814851.ppm  event_16-11-43.914869.ppm  event_16-12-20.014859.ppm  event_16-12-56.114855.ppm
event_16-10-31.814854.ppm  event_16-11-07.914868.ppm  event_16-11-44.014846.ppm  event_16-12-20.114875.ppm  event_16-12-56.214830.ppm
event_16-10-31.914848.ppm  event_16-11-08.014868.ppm  event_16-11-44.114860.ppm  event_16-12-20.214891.ppm  event_16-12-56.314876.ppm
event_16-10-32.014859.ppm  event_16-11-08.114863.ppm  event_16-11-44.214867.ppm  event_16-12-20.314851.ppm  event_16-12-56.414825.ppm
event_16-10-32.114852.ppm  event_16-11-08.214857.ppm  event_16-11-44.314841.ppm  event_16-12-20.414836.ppm  event_16-12-56.514815.ppm
event_16-10-32.214857.ppm  event_16-11-08.314868.ppm  event_16-11-44.414850.ppm  event_16-12-20.514841.ppm  event_16-12-56.614848.ppm
event_16-10-32.314844.ppm  event_16-11-08.414889.ppm  event_16-11-44.514857.ppm  event_16-12-20.614851.ppm  event_16-12-56.714843.ppm
event_16-10-32.414851.ppm  event_16-11-08.514886.ppm  event_16-11-44.614848.ppm  event_16-12-20.714845.ppm  event_16-12-56.814855.ppm
event_16-10-32.514862.ppm  event_16-11-08.614879.ppm  event_16-11-44.714862.ppm  event_16-12-20.814869.ppm  event_16-12-56.914858.ppm
event_16-10-32.614856.ppm  event_16-11-08.714870.ppm  event_16-11-44.814838.ppm  event_16-12-20.914856.ppm  event_16-12-57.014833.ppm
event_16-10-32.714865.ppm  event_16-11-08.814871.ppm  event_16-11-44.914835.ppm  event_16-12-21.014860.ppm  event_16-12-57.114824.ppm
event_16-10-32.814855.ppm  event_16-11-08.914871.ppm  event_16-11-45.014871.ppm  event_16-12-21.114861.ppm  event_16-12-57.214836.ppm
event_16-10-32.914839.ppm  event_16-11-09.014875.ppm  event_16-11-45.114845.ppm  event_16-12-21.214869.ppm  event_16-12-57.314831.ppm
event_16-10-33.014854.ppm  event_16-11-09.114917.ppm  event_16-11-45.214860.ppm  event_16-12-21.314874.ppm  event_16-12-57.414840.ppm
event_16-10-33.114849.ppm  event_16-11-09.214881.ppm  event_16-11-45.314871.ppm  event_16-12-21.414903.ppm  event_16-12-57.514849.ppm
event_16-10-33.214851.ppm  event_16-11-09.314885.ppm  event_16-11-45.414858.ppm  event_16-12-21.514871.ppm  event_16-12-57.614833.ppm
event_16-10-33.314872.ppm  event_16-11-09.414868.ppm  event_16-11-45.514850.ppm  event_16-12-21.614896.ppm  event_16-12-57.714831.ppm
event_16-10-33.414837.ppm  event_16-11-09.514861.ppm  event_16-11-45.614841.ppm  event_16-12-21.714886.ppm  event_16-12-57.814858.ppm
event_16-10-33.514846.ppm  event_16-11-09.614906.ppm  event_16-11-45.714854.ppm  event_16-12-21.814893.ppm  event_16-12-57.914876.ppm
event_16-10-33.614852.ppm  event_16-11-09.714901.ppm  event_16-11-45.814841.ppm  event_16-12-21.914886.ppm  event_16-12-58.014834.ppm
event_16-10-33.714839.ppm  event_16-11-09.814874.ppm  event_16-11-45.914853.ppm  event_16-12-22.014883.ppm  event_16-12-58.114840.ppm
event_16-10-33.814837.ppm  event_16-11-09.914876.ppm  event_16-11-46.014885.ppm  event_16-12-22.114903.ppm  event_16-12-58.214850.ppm
event_16-10-33.914862.ppm  event_16-11-10.014838.ppm  event_16-11-46.114839.ppm  event_16-12-22.214903.ppm  event_16-12-58.314850.ppm
event_16-10-34.014850.ppm  event_16-11-10.114836.ppm  event_16-11-46.214844.ppm  event_16-12-22.314870.ppm  event_16-12-58.414872.ppm
event_16-10-34.114846.ppm  event_16-11-10.214895.ppm  event_16-11-46.314854.ppm  event_16-12-22.414896.ppm  event_16-12-58.514825.ppm
event_16-10-34.214855.ppm  event_16-11-10.314856.ppm  event_16-11-46.414852.ppm  event_16-12-22.514923.ppm  event_16-12-58.614836.ppm
event_16-10-34.314837.ppm  event_16-11-10.414853.ppm  event_16-11-46.514887.ppm  event_16-12-22.614880.ppm  event_16-12-58.714851.ppm
event_16-10-34.414859.ppm  event_16-11-10.514846.ppm  event_16-11-46.614845.ppm  event_16-12-22.714880.ppm  event_16-12-58.814838.ppm
event_16-10-34.514869.ppm  event_16-11-10.614837.ppm  event_16-11-46.714847.ppm  event_16-12-22.814900.ppm  event_16-12-58.914828.ppm
event_16-10-34.614846.ppm  event_16-11-10.714825.ppm  event_16-11-46.814841.ppm  event_16-12-22.914890.ppm  event_16-12-59.014850.ppm
event_16-10-34.714845.ppm  event_16-11-10.814884.ppm  event_16-11-46.914846.ppm  event_16-12-23.014947.ppm  event_16-12-59.114850.ppm
event_16-10-34.814851.ppm  event_16-11-10.914831.ppm  event_16-11-47.014842.ppm  event_16-12-23.114844.ppm  event_16-12-59.214971.ppm
event_16-10-34.914847.ppm  event_16-11-11.014837.ppm  event_16-11-47.114896.ppm  event_16-12-23.214847.ppm  event_16-12-59.414777.ppm
event_16-10-35.014852.ppm  event_16-11-11.114844.ppm  event_16-11-47.214866.ppm  event_16-12-23.314868.ppm  event_16-12-59.414823.ppm
event_16-10-35.114866.ppm  event_16-11-11.214828.ppm  event_16-11-47.314861.ppm  event_16-12-23.414858.ppm  event_16-12-59.514861.ppm
event_16-10-35.214863.ppm  event_16-11-11.314829.ppm  event_16-11-47.414844.ppm  event_16-12-23.514854.ppm  event_16-12-59.614845.ppm
event_16-10-35.314854.ppm  event_16-11-11.414836.ppm  event_16-11-47.514855.ppm  event_16-12-23.614880.ppm  event_16-12-59.714849.ppm
event_16-10-35.414852.ppm  event_16-11-11.514896.ppm  event_16-11-47.614844.ppm  event_16-12-23.714836.ppm  event_16-12-59.814852.ppm
event_16-10-35.514847.ppm  event_16-11-11.614838.ppm  event_16-11-47.714841.ppm  event_16-12-23.814846.ppm  event_16-12-59.914843.ppm
event_16-10-35.614860.ppm  event_16-11-11.714840.ppm  event_16-11-47.814856.ppm  event_16-12-23.914862.ppm  event_16-13-00.014842.ppm
event_16-10-35.714870.ppm  event_16-11-11.814839.ppm  event_16-11-47.914859.ppm  event_16-12-24.014860.ppm  event_16-13-00.114869.ppm
event_16-10-35.814849.ppm  event_16-11-11.914826.ppm  event_16-11-48.014864.ppm  event_16-12-24.114877.ppm  event_16-13-00.214871.ppm
event_16-10-35.914846.ppm  event_16-11-12.014846.ppm  event_16-11-48.114860.ppm  event_16-12-24.214864.ppm  event_16-13-00.414784.ppm
event_16-10-36.014860.ppm  event_16-11-12.114854.ppm  event_16-11-48.214843.ppm  event_16-12-24.314837.ppm  event_16-13-00.414835.ppm
event_16-10-36.114861.ppm  event_16-11-12.214845.ppm  event_16-11-48.314844.ppm  event_16-12-24.414851.ppm  event_16-13-00.514852.ppm
event_16-10-36.214865.ppm  event_16-11-12.314854.ppm  event_16-11-48.414851.ppm  event_16-12-24.514844.ppm  event_16-13-00.614888.ppm
event_16-10-36.314858.ppm  event_16-11-12.414836.ppm  event_16-11-48.514851.ppm  event_16-12-24.614834.ppm  event_16-13-00.714853.ppm
event_16-10-36.414849.ppm  event_16-11-12.514833.ppm  event_16-11-48.614857.ppm  event_16-12-24.714889.ppm  event_16-13-00.814861.ppm
event_16-10-36.514846.ppm  event_16-11-12.614843.ppm  event_16-11-48.714873.ppm  event_16-12-24.814835.ppm  event_16-13-00.914872.ppm
event_16-10-36.614854.ppm  event_16-11-12.714897.ppm  event_16-11-48.814834.ppm  event_16-12-24.914842.ppm  event_16-13-01.015034.ppm
event_16-10-36.714846.ppm  event_16-11-12.814869.ppm  event_16-11-48.914847.ppm  event_16-12-25.014826.ppm  event_16-13-01.114872.ppm
event_16-10-36.814850.ppm  event_16-11-12.914860.ppm  event_16-11-49.014859.ppm  event_16-12-25.114857.ppm  event_16-13-01.214899.ppm
event_16-10-36.914862.ppm  event_16-11-13.014834.ppm  event_16-11-49.114861.ppm  event_16-12-25.214859.ppm  event_16-13-01.314845.ppm
event_16-10-37.014850.ppm  event_16-11-13.114833.ppm  event_16-11-49.214886.ppm  event_16-12-25.414784.ppm  event_16-13-01.414832.ppm
event_16-10-37.114855.ppm  event_16-11-13.214887.ppm  event_16-11-49.314849.ppm  event_16-12-25.514793.ppm  event_16-13-01.514860.ppm
event_16-10-37.214862.ppm  event_16-11-13.314841.ppm  event_16-11-49.414859.ppm  event_16-12-25.614795.ppm  event_16-13-01.614845.ppm
event_16-10-37.314844.ppm  event_16-11-13.414826.ppm  event_16-11-49.514860.ppm  event_16-12-25.714799.ppm  event_16-13-01.714860.ppm
event_16-10-37.414856.ppm  event_16-11-13.514851.ppm  event_16-11-49.614850.ppm  event_16-12-25.814803.ppm  event_16-13-01.814833.ppm
event_16-10-37.514852.ppm  event_16-11-13.614839.ppm  event_16-11-49.714905.ppm  event_16-12-25.914803.ppm  
event_16-10-37.614862.ppm  event_16-11-13.714863.ppm  event_16-11-49.814837.ppm  event_16-12-26.014792.ppm  
event_16-10-37.714842.ppm  event_16-11-13.814847.ppm  event_16-11-49.914856.ppm  event_16-12-26.114795.ppm  
event_16-10-37.814853.ppm  event_16-11-13.914862.ppm  event_16-11-50.014847.ppm  event_16-12-26.214792.ppm

"""  # Replace ... with the full block of filenames

# === Constants ===
EXPECTED_INTERVAL = 0.1 if USE_10HZ else 1.0
FILENAME_REGEX = r"event_(\d{2})-(\d{2})-(\d{2})\.(\d{6})\.ppm"

# === Parse timestamps ===
def extract_timestamps(text):
    matches = re.findall(FILENAME_REGEX, text)
    times = []
    for h, m, s, ms in matches:
        dt = datetime.strptime(f"{h}:{m}:{s}.{ms}", "%H:%M:%S.%f")
        times.append(dt)
    times.sort()
    return times

def compute_deltas(times):
    timestamps_sec = [t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6 for t in times]
    deltas = np.diff(timestamps_sec)
    return deltas

def plot_deviation(deltas):
    average = np.mean(deltas)
    deviations = deltas - EXPECTED_INTERVAL
    plt.figure(figsize=(10, 5))
    plt.plot(deviations, 'o', markersize=4)
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.title(f"Deviation from {EXPECTED_INTERVAL:.2f}s Interval ({'10Hz' if USE_10HZ else '1Hz'})")
    plt.xlabel("Frame Index")
    plt.ylabel("Time Deviation (s)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# === Run ===
if __name__ == "__main__":
    timestamps = extract_timestamps(TIMESTAMP_TEXT)
    if len(timestamps) < 2:
        print("Not enough timestamps to compute deltas.")
    else:
        deltas = compute_deltas(timestamps)
        plot_deviation(deltas)
