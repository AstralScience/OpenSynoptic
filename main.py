import time
import types
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from ecmwf.opendata.client import Client

console = Console(force_terminal=True)

from datetime import datetime, timezone, timedelta
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from metpy.units import units
from metpy.calc import *
from cmap import Colormap
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pint import Quantity
import pandas as pd
import logging
from collections import deque
from rich.live import Live
logging.getLogger("cfgrib").setLevel(logging.ERROR)

console.print(
   Panel(
      Text.from_markup("Welcome to [cyan][bold]OpenSynoptic![/bold][/cyan]", justify='center'),
      subtitle="The free, open-source weather data viewer",
      expand=True
   )
)

resolution = 0.1 if 'y' in console.input("Would you like to use the 0.1 degree resolution (the alternative is the 0.25 degree resolution) [y/N]: ").lower() else 0.25
temperature_cm = Colormap("tol:rainbow_PuBr").to_mpl()
wind_cm = Colormap("imagej:ice").to_mpl()
rain_cm = mcolors.LinearSegmentedColormap.from_list("rain_smooth", ["white", "dodgerblue", "green", "yellow", "orange", "red", "maroon"], N=256)
rh_cm = Colormap("cmasher:prinsenvlag").to_mpl()
pressure_cm = Colormap("cmocean:balance").to_mpl()

client = Client(source="google", model="ifs", resol=("0p1" if resolution == 0.1 else "0p25"))
def int_query(input_query: str, default_message: str, default: float, restriction: types.FunctionType, reject_message: str):
   try:
      value = int(console.input(input_query))
      if not restriction(value):
         print(reject_message)
         print(default_message)
         value = default
   except Exception as e:
      print(e)
      print(default_message)
      value = default
   return value
min_3h = int_query("Input the [bold]minimum[/] step you would like to use (every increase of 1 is an increase in 3h): ", "The default 0h minimum step will be chosen.", 0, lambda x : x >= 0, "Minimum step must be at least 0.")
max_3h = int_query("Input the [bold]maximum[/] step you would like to use (every increase of 1 is an increase in 3h): ", "The default 90h maximum step will be chosen.", 30, lambda x : x >= min_3h, "Maximum step must be larger than minimum step.")
latest_run = client.latest(type="fc", step=0, param=["2t", "10u", "10v", "tp", "2d", "msl"])
first_load = "y" in console.input(f"Is this your [italic]first time[/italic] retrieving data from ECMWF Open Data for the following time ({latest_run}), at this resolution ({resolution}°), and for the steps {3*min_3h}h - {3*max_3h}h? [y/N]: ").lower()
if first_load:
   client.retrieve(
      step=[i*3 for i in range(min_3h, max_3h+1)],
      type="fc",
      param=["2t", "10u", "10v", "tp", "2d", "msl"],
      target="ecmwf_forecast.grib2"
   )

# Either rounds up, rounds down, or normally rounds a value.
# If correction_type is positive, the value is rounded up. If correction_type is negative, the value is rounded down. If correction_type is 0, the value is rounded normally.
def correct(value: float, correction_type: float):
   if correction_type > 0:
      return np.ceil(value)
   elif correction_type < 0:
      return np.floor(value)
   else:
      return np.round(value)

def float_query(input_query: str, default_message: str, default: float, correction_type: float, restriction: types.FunctionType, reject_message: str):
   try:
      value = float(console.input(input_query))
      if resolution == 0.1:
         value = correct(value * 10, correction_type) / 10
      else:
         value = correct(value * 4, correction_type) / 4
      if not restriction(value):
         console.print(reject_message)
         console.print(default_message)
         value = default
   except Exception as e:
      console.print(e)
      console.print(default_message)
      value = default
   return value

NORTH = float_query("Input the [b]north[/] latitude: ", "The default 90 degrees north latitude will be chosen.", 90, 1, lambda x : -90 <= x <= 90, "The north latitude must be between -90 degrees and 90 degrees.")
SOUTH = float_query("Input the [b]south[/] latitude: ", "The default -90 degrees south latitude will be chosen.", -90, -1, lambda x : (-90 <= x <= 90 and x < NORTH), "The south latitude must be between -90 degrees and 90 degrees and must be lower than the north latitude.")
WEST = float_query("Input the [b]west[/] longitude: ", "The default -180 degrees west longitude will be chosen.", -180, -1, lambda x : -180 <= x <= 180, "The west longitude must be between -180 degrees and 180 degrees.")
EAST = float_query("Input the [b]east[/] longitude: ", "The default 180 degrees east longitude will be chosen.", 180, 1, lambda x : (-180 <= x <= 180 and x > WEST), "The east longitude must be between -180 degrees and 180 degrees and must be higher than the west longitude.")

longitude_slice = slice(WEST, EAST)
latitude_slice = slice(NORTH, SOUTH)

def data_loader(step: int):
   step_string = pd.Timedelta(f"{step}h")
   prev_step_string = pd.Timedelta(f"{step-3}h")
   next_step_string = pd.Timedelta(f"{step+3}h")
   ds_2 = xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                          backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 2}}).sel(
      longitude=longitude_slice, latitude=latitude_slice, step=step_string) if max_3h > min_3h else (xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                          backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 2}}).sel(
      longitude=longitude_slice, latitude=latitude_slice))
   ds_10 = xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                           backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 10}}).sel(
      longitude=longitude_slice, latitude=latitude_slice, step=step_string) if max_3h > min_3h else (xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                          backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround", "level": 10}}).sel(
      longitude=longitude_slice, latitude=latitude_slice))
   ds_surface = xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                                backend_kwargs={"filter_by_keys": {"typeOfLevel": "surface"}}).sel(
      longitude=longitude_slice, latitude=latitude_slice, step=step_string) if max_3h > min_3h else (xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                          backend_kwargs={"filter_by_keys": {"typeOfLevel": "surface"}}).sel(
      longitude=longitude_slice, latitude=latitude_slice))
   ds_surface_prev = xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                                backend_kwargs={"filter_by_keys": {"typeOfLevel": "surface"}}).sel(
      longitude=longitude_slice, latitude=latitude_slice, step=prev_step_string) if step >= min_3h * 3 + 3 else None
   ds_surface_next = xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                                backend_kwargs={"filter_by_keys": {"typeOfLevel": "surface"}}).sel(
      longitude=longitude_slice, latitude=latitude_slice, step=next_step_string) if step <= max_3h * 3 - 3 else None
   ds_sea = xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                            backend_kwargs={"filter_by_keys": {"typeOfLevel": "meanSea"}}).sel(
      longitude=longitude_slice, latitude=latitude_slice, step=step_string) if max_3h > min_3h else (xr.open_dataset("ecmwf_forecast.grib2", engine="cfgrib",
                          backend_kwargs={"filter_by_keys": {"typeOfLevel": "meanSea"}}).sel(
      longitude=longitude_slice, latitude=latitude_slice))

   temperature_K = ds_2['t2m'].to_numpy() * units.K
   temperature_C = temperature_K.to('degC')
   dew_point_K = ds_2['d2m'].to_numpy() * units.K
   dew_point_C = dew_point_K.to('degC')
   relative_humidity = relative_humidity_from_dewpoint(temperature_C, dew_point_C)
   wind_u_ms = ds_10['u10'].to_numpy() * units.m / units.s
   wind_v_ms = ds_10['v10'].to_numpy() * units.m / units.s
   wind_u_kt = wind_u_ms.to('kt')
   wind_v_kt = wind_v_ms.to('kt')
   wind_speed_kt = np.sqrt(wind_u_kt ** 2 + wind_v_kt ** 2)
   mean_sea_pressure_Pa = ds_sea['msl'].to_numpy() * units.Pa
   mean_sea_pressure_hPa = mean_sea_pressure_Pa.to('hPa')
   longitude = ds_2['longitude'].to_numpy()
   latitude = ds_2['latitude'].to_numpy()
   total_precipitation_mmh = None
   accum_precip = ds_surface['tp'].to_numpy() * units.m
   if 3 * min_3h + 3 <= step <= 3 * max_3h - 3:
      accum_precip_prev = ds_surface_prev['tp'].to_numpy() * units.m
      accum_precip_next = ds_surface_next['tp'].to_numpy() * units.m
      total_precipitation_mh = (accum_precip_next - accum_precip_prev) / 6
      total_precipitation_mmh = total_precipitation_mh.to(units.mm)
   elif step > 3 * max_3h - 3 and max_3h - min_3h > 0:
      accum_precip_prev = ds_surface_prev['tp'].to_numpy() * units.m
      total_precipitation_mh = (accum_precip - accum_precip_prev) / 3
      total_precipitation_mmh = total_precipitation_mh.to(units.mm)
   elif step < 3 * min_3h + 3 and max_3h - min_3h > 0:
      accum_precip_next = ds_surface_next['tp'].to_numpy() * units.m
      total_precipitation_mh = (accum_precip_next - accum_precip) / 3
      total_precipitation_mmh = total_precipitation_mh.to(units.mm)

   return {
      "temp": temperature_C.m,
      "dew": dew_point_C.m,
      "rh": relative_humidity.m,
      "wind": wind_speed_kt.m,
      "wind_u": wind_u_kt.m,
      "wind_v": wind_v_kt.m,
      "msl": mean_sea_pressure_hPa.m,
      "long": longitude,
      "lat": latitude,
      "tp": total_precipitation_mmh.m if total_precipitation_mmh is not None else np.zeros((latitude.size, longitude.size)),
   }

logs = []
def log_panel():
   body = Text("\n").join(logs) if logs else Text("No logs!", style='dim')
   return Panel(body, title="Logs", border_style="cyan")

wind_barb_length = 6
wind_barb_space = 5
mode = 0

def log_prog(text):
   with Live(log_panel(), console=console, refresh_per_second=4) as live:
      logs.append(Text.from_markup(f"[yellow][b]PROG:[/] {text}[/yellow]"))
      live.update(log_panel())
def log_succ(text):
   with Live(log_panel(), console=console, refresh_per_second=4) as live:
      logs.append(Text.from_markup(f"[green][b]SUCC:[/] {text}[/green]"))
      live.update(log_panel())
def log(text):
   with Live(log_panel(), console=console, refresh_per_second=4) as live:
      logs.append(Text.from_markup(f"[b]LOG:[/] {text}"))
      live.update(log_panel())

log_prog("Loading Step: [b]+0h[/]")
dataset = data_loader(int(3 * min_3h))
current_step = min_3h
temperatures = []
dew_points = []
relative_humidity = []

wind_speeds = []
wind_u = []
wind_v = []
msl = []
longitudes = []
latitudes = []
total_precip = []
temperatures.append(dataset['temp'])
dew_points.append(dataset['dew'])
relative_humidity.append(dataset['rh'])
wind_speeds.append(dataset['wind'])
wind_u.append(dataset['wind_u'])
wind_v.append(dataset['wind_v'])
msl.append(dataset['msl'])
longitudes.append(dataset['long'])
latitudes.append(dataset['lat'])
total_precip.append(dataset['tp'])
log_succ("Finished Loading!")
with Live(log_panel(), console=console, refresh_per_second=4) as live:
   for i in range(min_3h + 1, max_3h + 1):
      log_prog(f"Loading Step: [b]+{3 * i}h[/]")
      live.update(log_panel())
      dataset = data_loader(3 * i)
      temperatures.append(dataset['temp'])
      dew_points.append(dataset['dew'])
      relative_humidity.append(dataset['rh'])
      wind_speeds.append(dataset['wind'])
      wind_u.append(dataset['wind_u'])
      wind_v.append(dataset['wind_v'])
      msl.append(dataset['msl'])
      longitudes.append(longitudes[0])
      latitudes.append(latitudes[0])
      total_precip.append(dataset['tp'])
      log_succ("Finished Loading!")
      live.update(log_panel())
   log_succ("Finished Loading all Steps!")
   live.update(log_panel())

time.sleep(1)

fig, ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
ax.coastlines(resolution='110m', color='gray', linewidth=1)
ax.add_feature(cfeature.BORDERS, edgecolor='gray', linewidth=0.8, linestyle='-')
ax.add_feature(cfeature.STATES, edgecolor='gray', linewidth=0.5)
color_map = ax.pcolormesh(longitudes[current_step], latitudes[current_step], dataset["temp"], cmap=temperature_cm, vmin=-20, vmax=40)
wind_barbs = ax.barbs(longitudes[current_step][::wind_barb_space], latitudes[current_step][::wind_barb_space], wind_u[current_step][::wind_barb_space, ::wind_barb_space], wind_v[current_step][::wind_barb_space, ::wind_barb_space], length=wind_barb_length)
isobars = ax.contour(longitudes[current_step], latitudes[current_step], msl[current_step], colors=(0, 0, 0, 1))
isobars.clabel()
color_cbar = fig.colorbar(color_map, label="Temperature (°C)")
copyright_caption = plt.figtext(0.01, 0.01, f"Chart created using adapted ECMWF Open Data (IFS). Copyright © 2026 European Centre for Medium-Range Weather Forecasts (ECMWF), source www.ecmwf.int, licensed under CC BY 4.0\nhttps://creativecommons.org/licenses/by/4.0/\nECMWF accepts no liability for errors or omissions in the data.", ha="left", va="bottom")
value_caption = plt.figtext(0.01, 0.99, f"Click a cell to find its value", ha="left", va="top")
plt.title(f"ECMWF-Opendata Forecasted Analysis Valid {latest_run}z, Obs: {latest_run}z")
plt.ion()
plt.show()
log_succ("Finished Loading Figure!")

def change_mode(mode_int):
   global color_cbar, color_map, wind_barbs, dataset, isobars, logs
   log_prog("Changing Mode")
   color_cbar.remove()
   color_map.remove()
   if mode_int == 0:
      color_map = ax.pcolormesh(longitudes[current_step], latitudes[current_step], temperatures[current_step], cmap=temperature_cm, vmin=-20, vmax=40)
      color_cbar = fig.colorbar(color_map, label="Temperature (°C)")
   elif mode_int == 1:
      color_map = ax.pcolormesh(longitudes[current_step], latitudes[current_step], dew_points[current_step], cmap=temperature_cm, vmin=-20, vmax=40)
      color_cbar = fig.colorbar(color_map, label="Dew Point (°C)")
   elif mode_int == 2:
      color_map = ax.pcolormesh(longitudes[current_step], latitudes[current_step], relative_humidity[current_step], cmap=rh_cm, vmin=0, vmax=1)
      color_cbar = fig.colorbar(color_map, label="Relative Humidity")
   elif mode_int == 3:
      color_map = ax.pcolormesh(longitudes[current_step], latitudes[current_step], wind_speeds[current_step], cmap=wind_cm, vmin=0, vmax=100)
      color_cbar = fig.colorbar(color_map, label="Wind Speed (kt)")
   elif mode_int == 4:
      color_map = ax.pcolormesh(longitudes[current_step], latitudes[current_step], total_precip[current_step], cmap=rain_cm, vmin=0, vmax=20)
      color_cbar = fig.colorbar(color_map, label="Total Precipitation (mm/h) (est.)")
   elif mode_int == 5:
      color_map = ax.pcolormesh(longitudes[current_step], latitudes[current_step], msl[current_step], cmap=pressure_cm, vmin=980, vmax=1040)
      color_cbar = fig.colorbar(color_map, label="Mean Sea Level Pressure (hPa)")
   wind_barbs.remove()
   wind_barbs = ax.barbs(longitudes[current_step][::wind_barb_space], latitudes[current_step][::wind_barb_space],
                         wind_u[current_step][::wind_barb_space, ::wind_barb_space],
                         wind_v[current_step][::wind_barb_space, ::wind_barb_space], length=wind_barb_length)
   isobars.remove()
   isobars = ax.contour(longitudes[current_step], latitudes[current_step], msl[current_step], colors=(0, 0, 0, 1))
   isobars.clabel()
   log_succ("Mode Changed!")



def on_key(event):
   global wind_barbs, wind_barb_length, wind_barb_space, mode, current_step, dataset
   if True:
      if event.key == "ctrl+b":
         log_prog("Extending Barbs")
         wind_barb_length += 1
         wind_barbs.remove()
         wind_barbs = ax.barbs(longitudes[current_step][::wind_barb_space], latitudes[current_step][::wind_barb_space], wind_u[current_step][::wind_barb_space, ::wind_barb_space], wind_v[current_step][::wind_barb_space, ::wind_barb_space], length=wind_barb_length)
         log_succ("Barbs Extended!")
      elif event.key == "alt+b":
         log_prog("Shorterning Barbs")
         wind_barb_length -= 1
         wind_barbs.remove()
         wind_barbs = ax.barbs(longitudes[current_step][::wind_barb_space], latitudes[current_step][::wind_barb_space], wind_u[current_step][::wind_barb_space, ::wind_barb_space], wind_v[current_step][::wind_barb_space, ::wind_barb_space], length=wind_barb_length)
         log_succ("Barbs Shorterned!")
      elif event.key == "ctrl+d":
         log_prog("Increasing Barb Distance")
         wind_barb_space += 1
         wind_barbs.remove()
         wind_barbs = ax.barbs(longitudes[current_step][::wind_barb_space], latitudes[current_step][::wind_barb_space],
                               wind_u[current_step][::wind_barb_space, ::wind_barb_space],
                               wind_v[current_step][::wind_barb_space, ::wind_barb_space], length=wind_barb_length)
         log_succ("Barb Distance Increased!")
      elif event.key == "alt+d":
         log_prog("Decreasing Barb Distance")
         wind_barb_space -= 1
         wind_barb_space = max(1, wind_barb_space)
         wind_barbs.remove()
         wind_barbs = ax.barbs(longitudes[current_step][::wind_barb_space], latitudes[current_step][::wind_barb_space],
                               wind_u[current_step][::wind_barb_space, ::wind_barb_space],
                               wind_v[current_step][::wind_barb_space, ::wind_barb_space], length=wind_barb_length)
         log_succ("Barb Distance Decreased!")
      elif event.key == "ctrl+up":
         mode += 1
         mode %= 6
         change_mode(mode)
      elif event.key == "ctrl+down":
         mode -= 1
         mode %= 6
         change_mode(mode)
      elif event.key == "alt+up":
         log_prog("Changing Step")
         current_step = min(max_3h, current_step + 1)
         change_mode(mode)
         plt.title(
            f"ECMWF-Opendata Forecasted Analysis Valid {latest_run + timedelta(hours=3*current_step)}z, Obs: {latest_run}z")
         log_succ(f"Step Changed to [b]{current_step}h[/b]!")
      elif event.key == "alt+down":
         log_prog("Changing Step")
         current_step = max(min_3h, current_step - 1)
         change_mode(mode)
         plt.title(
            f"ECMWF-Opendata Forecasted Analysis Valid {latest_run + timedelta(hours=3*current_step)}z, Obs: {latest_run}z")
         log_succ(f"Step Changed to [b]{current_step}h[/b]!")

def on_click(event):
   if event.inaxes == ax:
      col = round((event.xdata - WEST - resolution) / resolution)
      row = round((NORTH - SOUTH) // resolution - round((event.ydata - SOUTH - resolution) / resolution) - 1)
      log(f"Pressed Cell ({col, row}) at coordinates {event.xdata}°, {event.ydata}°")
      if mode == 0:
         value_caption.set_text(temperatures[current_step][row, col])
      elif mode == 1:
         value_caption.set_text(dew_points[current_step][row, col])
      elif mode == 2:
         value_caption.set_text(relative_humidity[current_step][row, col])
      elif mode == 3:
         value_caption.set_text(wind_speeds[current_step][row, col])
      elif mode == 4:
         value_caption.set_text(total_precip[current_step][row, col])
      elif mode == 5:
         value_caption.set_text(msl[current_step][row, col])
      log(f"Value at Cell: {value_caption.get_text()}")



fig.canvas.mpl_connect('key_press_event', on_key)
fig.canvas.mpl_connect('button_press_event', on_click)
while True:
   fig.canvas.draw_idle()
   fig.canvas.flush_events()
   time.sleep(0.1)



