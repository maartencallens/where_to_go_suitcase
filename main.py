#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
import requests


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


@dataclass
class ForecastPoint:
	latitude: float
	longitude: float
	distance_km: float
	score: float
	avg_temp_c: float
	total_precip_mm: float
	avg_cloud_cover_pct: float
	avg_wind_kmh: float


PERIOD_PRESETS_HOURS = {
	"half-day": 12,
	"1-day": 24,
	"4-days": 96,
	"1-week": 168,
}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=(
			"Find the best weather in a circular region around a location and generate a heatmap."
		)
	)
	parser.add_argument(
		"--center",
		type=str,
		default="Kortrijk, Belgium",
		help="Center location name for geocoding (default: Kortrijk, Belgium).",
	)
	parser.add_argument("--lat", type=float, help="Center latitude (overrides --center).")
	parser.add_argument("--lon", type=float, help="Center longitude (overrides --center).")
	parser.add_argument(
		"--radius-km",
		type=float,
		default=50.0,
		help="Search radius in km (default: 50).",
	)
	parser.add_argument(
		"--period",
		choices=tuple(PERIOD_PRESETS_HOURS.keys()),
		default="1-day",
		help="Forecast period preset (default: 1-day).",
	)
	parser.add_argument(
		"--hours",
		type=int,
		help="Forecast period in hours (overrides --period).",
	)
	parser.add_argument(
		"--grid-km",
		type=float,
		default=5.0,
		help="Grid spacing in km for sampling points (default: 5).",
	)
	parser.add_argument(
		"--output",
		type=str,
		default="weather_heatmap.html",
		help="Output interactive heatmap HTML file (default: weather_heatmap.html).",
	)
	parser.add_argument(
		"--csv",
		type=str,
		default="weather_scores.csv",
		help="Output CSV with sampled scores (default: weather_scores.csv).",
	)
	parser.add_argument(
		"--best-top-n",
		type=int,
		default=5,
		help="Show the top N best points in console output (default: 5).",
	)
	return parser.parse_args()


def resolve_center(center: str, lat: float | None, lon: float | None) -> Tuple[str, float, float]:
	if lat is not None or lon is not None:
		if lat is None or lon is None:
			raise ValueError("When using coordinates, both --lat and --lon are required.")
		return f"{lat:.4f}, {lon:.4f}", float(lat), float(lon)

	response = requests.get(
		GEOCODING_URL,
		params={"name": center, "count": 1, "language": "en", "format": "json"},
		timeout=20,
	)
	response.raise_for_status()
	payload = response.json()
	results = payload.get("results") or []
	if not results:
		raise ValueError(f"Could not geocode center location: {center}")

	best = results[0]
	label = ", ".join(
		p
		for p in [best.get("name"), best.get("admin1"), best.get("country")]
		if p is not None
	)
	return label, float(best["latitude"]), float(best["longitude"])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
	r = 6371.0088
	p1 = math.radians(lat1)
	p2 = math.radians(lat2)
	dp = math.radians(lat2 - lat1)
	dl = math.radians(lon2 - lon1)
	a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
	return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def generate_grid_points(
	center_lat: float, center_lon: float, radius_km: float, grid_km: float
) -> List[Tuple[float, float, float]]:
	if radius_km <= 0:
		raise ValueError("--radius-km must be > 0")
	if grid_km <= 0:
		raise ValueError("--grid-km must be > 0")

	lat_step = grid_km / 110.574
	lon_scale = max(0.1, math.cos(math.radians(center_lat)))
	lon_step = grid_km / (111.320 * lon_scale)

	max_lat_delta = radius_km / 110.574
	max_lon_delta = radius_km / (111.320 * lon_scale)

	points: List[Tuple[float, float, float]] = []
	lat = center_lat - max_lat_delta
	while lat <= center_lat + max_lat_delta + 1e-12:
		lon = center_lon - max_lon_delta
		while lon <= center_lon + max_lon_delta + 1e-12:
			dist = haversine_km(center_lat, center_lon, lat, lon)
			if dist <= radius_km:
				points.append((lat, lon, dist))
			lon += lon_step
		lat += lat_step

	if not points:
		raise RuntimeError("No grid points generated. Try a larger radius or smaller grid spacing.")
	return points


def estimate_score(
	temperature_c: np.ndarray,
	precipitation_mm: np.ndarray,
	cloud_cover_pct: np.ndarray,
	wind_kmh: np.ndarray,
) -> float:
	# Score components normalized between 0 and 100 and then blended.
	temp_score = np.maximum(0, 100 - np.abs(temperature_c - 22) * 5)
	precip_score = np.maximum(0, 100 - precipitation_mm * 35)
	cloud_score = np.maximum(0, 100 - cloud_cover_pct)
	wind_score = np.maximum(0, 100 - np.maximum(0, wind_kmh - 10) * 4)

	score = (
		0.35 * np.mean(temp_score)
		+ 0.35 * np.mean(precip_score)
		+ 0.20 * np.mean(cloud_score)
		+ 0.10 * np.mean(wind_score)
	)
	return float(np.clip(score, 0, 100))


def _take_hours(values: Sequence[float], hours: int) -> np.ndarray:
	arr = np.asarray(values, dtype=float)
	if arr.size == 0:
		return arr
	return arr[: min(hours, arr.size)]


def _score_from_hourly(hourly: dict, lat: float, lon: float, hours: int) -> Tuple[float, float, float, float, float]:
	temp = _take_hours(hourly.get("temperature_2m", []), hours)
	precip = _take_hours(hourly.get("precipitation", []), hours)
	clouds = _take_hours(hourly.get("cloud_cover", []), hours)
	wind = _take_hours(hourly.get("wind_speed_10m", []), hours)

	min_len = min(len(temp), len(precip), len(clouds), len(wind))
	if min_len == 0:
		raise RuntimeError(f"No hourly forecast returned for point ({lat}, {lon}).")

	temp = temp[:min_len]
	precip = precip[:min_len]
	clouds = clouds[:min_len]
	wind = wind[:min_len]

	score = estimate_score(temp, precip, clouds, wind)
	return score, float(np.mean(temp)), float(np.sum(precip)), float(np.mean(clouds)), float(np.mean(wind))


def fetch_point_forecast(lat: float, lon: float, hours: int) -> Tuple[float, float, float, float, float]:
	forecast_days = min(16, max(1, math.ceil(hours / 24)))
	response = requests.get(
		FORECAST_URL,
		params={
			"latitude": lat,
			"longitude": lon,
			"hourly": "temperature_2m,precipitation,cloud_cover,wind_speed_10m",
			"forecast_days": forecast_days,
			"timezone": "auto",
		},
		timeout=20,
	)
	response.raise_for_status()

	payload = response.json()
	hourly = payload.get("hourly") or {}
	return _score_from_hourly(hourly, lat, lon, hours)


def fetch_batch_forecast(
	batch_points: Sequence[Tuple[float, float, float]], hours: int
) -> List[Tuple[float, float, float, float, float]]:
	forecast_days = min(16, max(1, math.ceil(hours / 24)))
	latitudes = ",".join(f"{lat:.6f}" for lat, _, _ in batch_points)
	longitudes = ",".join(f"{lon:.6f}" for _, lon, _ in batch_points)

	response = requests.get(
		FORECAST_URL,
		params={
			"latitude": latitudes,
			"longitude": longitudes,
			"hourly": "temperature_2m,precipitation,cloud_cover,wind_speed_10m",
			"forecast_days": forecast_days,
			"timezone": "auto",
		},
		timeout=30,
	)
	response.raise_for_status()

	payload = response.json()
	records = payload if isinstance(payload, list) else [payload]
	if len(records) != len(batch_points):
		raise RuntimeError(
			f"Batch forecast mismatch: expected {len(batch_points)} records, got {len(records)}"
		)

	out: List[Tuple[float, float, float, float, float]] = []
	for idx, record in enumerate(records):
		lat, lon, _ = batch_points[idx]
		hourly = (record or {}).get("hourly") or {}
		out.append(_score_from_hourly(hourly, lat, lon, hours))
	return out


def collect_scores(
	points: Iterable[Tuple[float, float, float]],
	hours: int,
) -> List[ForecastPoint]:
	points_list = list(points)
	scored: List[ForecastPoint] = []
	batch_size = 20
	for start_idx in range(0, len(points_list), batch_size):
		batch = points_list[start_idx : start_idx + batch_size]
		batch_scores = fetch_batch_forecast(batch, hours)
		for (lat, lon, dist), (score, avg_temp, total_precip, avg_cloud, avg_wind) in zip(
			batch, batch_scores
		):
			scored.append(
				ForecastPoint(
					latitude=lat,
					longitude=lon,
					distance_km=dist,
					score=score,
					avg_temp_c=avg_temp,
					total_precip_mm=total_precip,
					avg_cloud_cover_pct=avg_cloud,
					avg_wind_kmh=avg_wind,
				)
			)

	if not scored:
		# Fallback path kept as safety if API behavior changes unexpectedly.
		for lat, lon, dist in points_list:
			score, avg_temp, total_precip, avg_cloud, avg_wind = fetch_point_forecast(lat, lon, hours)
			scored.append(
				ForecastPoint(
					latitude=lat,
					longitude=lon,
					distance_km=dist,
					score=score,
					avg_temp_c=avg_temp,
					total_precip_mm=total_precip,
					avg_cloud_cover_pct=avg_cloud,
					avg_wind_kmh=avg_wind,
				)
			)
	return scored


def write_csv(path: str, data: Sequence[ForecastPoint]) -> None:
	with open(path, "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(
			[
				"latitude",
				"longitude",
				"distance_km",
				"score",
				"avg_temp_c",
				"total_precip_mm",
				"avg_cloud_cover_pct",
				"avg_wind_kmh",
			]
		)
		for point in data:
			writer.writerow(
				[
					f"{point.latitude:.6f}",
					f"{point.longitude:.6f}",
					f"{point.distance_km:.2f}",
					f"{point.score:.2f}",
					f"{point.avg_temp_c:.2f}",
					f"{point.total_precip_mm:.2f}",
					f"{point.avg_cloud_cover_pct:.2f}",
					f"{point.avg_wind_kmh:.2f}",
				]
			)


def plot_heatmap(
	data: Sequence[ForecastPoint],
	center_label: str,
	center_lat: float,
	center_lon: float,
	radius_km: float,
	output_file: str,
	hours: int,
) -> None:
	lats = np.array([p.latitude for p in data], dtype=float)
	lons = np.array([p.longitude for p in data], dtype=float)
	scores = np.array([p.score for p in data], dtype=float)

	hover_data = np.array(
		[
			[
				p.distance_km,
				p.avg_temp_c,
				p.total_precip_mm,
				p.avg_cloud_cover_pct,
				p.avg_wind_kmh,
			]
			for p in data
		],
		dtype=float,
	)

	theta = np.linspace(0, 2 * np.pi, 300)
	lat_radius_deg = radius_km / 110.574
	lon_radius_deg = radius_km / (111.320 * max(0.1, math.cos(math.radians(center_lat))))
	circle_lats = center_lat + lat_radius_deg * np.sin(theta)
	circle_lons = center_lon + lon_radius_deg * np.cos(theta)

	zoom = max(6.5, min(11.5, 11.5 - math.log(max(radius_km, 1.0), 2)))

	fig = go.Figure()
	fig.add_trace(
		go.Densitymap(
			lat=lats,
			lon=lons,
			z=scores,
			radius=25,
			colorscale="YlGnBu",
			zmin=0,
			zmax=100,
			colorbar={"title": "Weather score (0-100)"},
			hovertemplate="Score density<extra></extra>",
		)
	)

	fig.add_trace(
		go.Scattermap(
			lat=lats,
			lon=lons,
			mode="markers",
			marker={
				"size": 8,
				"color": scores,
				"cmin": 0,
				"cmax": 100,
				"colorscale": "YlGnBu",
				"opacity": 0.8,
				"showscale": False,
			},
			customdata=hover_data,
			hovertemplate=(
				"Lat: %{lat:.4f}<br>Lon: %{lon:.4f}<br>"
				"Score: %{marker.color:.1f}<br>"
				"Distance: %{customdata[0]:.1f} km<br>"
				"Avg temp: %{customdata[1]:.1f}C<br>"
				"Precip: %{customdata[2]:.1f} mm<br>"
				"Cloud: %{customdata[3]:.0f}%<br>"
				"Wind: %{customdata[4]:.1f} km/h"
				"<extra></extra>"
			),
			name="Sample points",
		)
	)

	fig.add_trace(
		go.Scattermap(
			lat=[center_lat],
			lon=[center_lon],
			mode="markers",
			marker={"size": 14, "color": "red", "symbol": "x"},
			name="Center",
			hovertemplate="Center location<extra></extra>",
		)
	)

	fig.add_trace(
		go.Scattermap(
			lat=circle_lats,
			lon=circle_lons,
			mode="lines",
			line={"width": 2, "color": "#d62728"},
			name="Search radius",
			hoverinfo="skip",
		)
	)

	fig.update_layout(
		title=f"Best Weather Heatmap ({hours}h) around {center_label}",
		map={
			"style": "carto-positron",
			"center": {"lat": center_lat, "lon": center_lon},
			"zoom": zoom,
		},
		margin={"l": 0, "r": 0, "t": 50, "b": 0},
		legend={"x": 0.01, "y": 0.99, "bgcolor": "rgba(255,255,255,0.75)"},
	)

	fig.write_html(output_file, include_plotlyjs="cdn")


def main() -> None:
	args = parse_args()
	hours = args.hours if args.hours is not None else PERIOD_PRESETS_HOURS[args.period]
	if hours <= 0:
		raise ValueError("Forecast period must be positive.")

	center_label, center_lat, center_lon = resolve_center(args.center, args.lat, args.lon)
	points = generate_grid_points(center_lat, center_lon, args.radius_km, args.grid_km)
	scored_points = collect_scores(points, hours)
	scored_points.sort(key=lambda x: x.score, reverse=True)

	write_csv(args.csv, scored_points)
	plot_heatmap(
		scored_points,
		center_label,
		center_lat,
		center_lon,
		args.radius_km,
		args.output,
		hours,
	)

	top_n = max(1, args.best_top_n)
	print("Top locations with best weather score:")
	for index, p in enumerate(scored_points[:top_n], start=1):
		print(
			f"{index}. lat={p.latitude:.4f}, lon={p.longitude:.4f}, "
			f"distance={p.distance_km:.1f} km, score={p.score:.1f}, "
			f"temp={p.avg_temp_c:.1f}C, precip={p.total_precip_mm:.1f}mm, "
			f"cloud={p.avg_cloud_cover_pct:.0f}%, wind={p.avg_wind_kmh:.1f}km/h"
		)

	print(f"\nSaved heatmap to: {args.output}")
	print(f"Saved sampled scores to: {args.csv}")


if __name__ == "__main__":
	main()
