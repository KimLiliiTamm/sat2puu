"""Read-only presentation helpers; no network, training or evaluation.

Notebook parameters and data objects remain editable.
"""
# Keskkond ja muudetavad valikud
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Patch
from affine import Affine
from IPython.display import display, Markdown
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as geometry_transform


import json
import forest_data
NAMES = {"MA":"Mänd", "KS":"Kask", "KU":"Kuusk", "LV":"Hall lepp",
         "LM":"Sanglepp", "HB":"Haab", "OTHER":"Muud"}
plt.rcParams.update({"figure.dpi":110, "savefig.dpi":140, "font.size":11,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "figure.facecolor":"white"})

def finish(fig):
    plt.show()
    plt.close(fig)

def boundary(ax, geometry, **style):
    parts = [geometry] if geometry.geom_type == "Polygon" else geometry.geoms
    for part in parts:
        for ring in [part.exterior, *part.interiors]:
            ax.plot(*ring.xy, **style)
def show_grid():
    # Joonista sama ala 10 m ja 20 m võrgus
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for ax, step in zip(axes, [10, 20]):
        for y in range(0, 20, step):
            for x in range(0, 20, step):
                ax.add_patch(Rectangle((x,y), step, step, facecolor="#dce8ef",
                                       edgecolor="#315b92", linewidth=2))
                ax.text(x+step/2, y+step/2, f"{step} × {step} m", ha="center", va="center")
        ax.set(xlim=(-1,21), ylim=(-1,21), xticks=[0,10,20], yticks=[0,10,20],
               xlabel="Maapind (m)", ylabel="Maapind (m)")
        ax.set_aspect("equal")
    axes[0].set_title("10 m kanal: 4 mõõdetud pikslit")
    axes[1].set_title("20 m kanal: 1 mõõdetud piksel")
    fig.suptitle("Sama 20 × 20 m ala · skeem, mitte satelliidipilt", fontsize=12)
    finish(fig)


def load_exploration(ROOT, SAMPLE_SIZE=1400):
    # Loe kohalik andmestik ja vali väike lõige
    dataset = forest_data.load_store(ROOT)  # suured massiivid avatakse read-only memory-map'ina
    sample = forest_data.choose_slice(dataset, n=SAMPLE_SIZE, seed=20261006, training_only=True)
    forest_stands = sample["parents"].copy()
    forest_stands["id"] = forest_stands["id"].astype(int)
    forest_stands["main_species_share"] = forest_stands[list(forest_data.SHARES)].max(axis=1)
    observations = forest_data.series_frame(dataset, sample["view_indices"])
    observations = observations.merge(forest_stands[["id", "dominant_species", "main_species_share"]], on="id",
                          how="left", validate="many_to_one")
    denominator = observations.B08 + observations.B04
    observations["NDVI"] = np.divide(observations.B08-observations.B04, denominator,
        out=np.full(len(observations), np.nan), where=np.isfinite(denominator) & (abs(denominator)>1e-8))
    print(f"Kohalik development-store: {len(dataset['parents']):,} eraldist, "
          f"{len(dataset['views']):,} aastavaadet. See ei ole kogu Sentinel-2 arhiiv.")
    print(f"Siinne lõige: {len(forest_stands)} eraldist, {len(sample['view_indices'])} aastavaadet.")
    preview = forest_stands[["id", "inventory_date"]].head(5).copy()
    preview["Registri koosseis"] = forest_stands.head(5).apply(lambda r: " + ".join(
        f"{r['share_'+s]:.0%} {NAMES[s].lower()}" for s in forest_data.SPECIES if r['share_'+s] >= .005), axis=1)
    display(preview.rename(columns={"id":"Eraldis", "inventory_date":"Inventuur"}).reset_index(drop=True))
    return dataset, forest_stands, observations

def show_gallery(ROOT, EXAMPLE_REGION="rapla", EXAMPLE_GROUP="mixed"):
    # Ava päris RGB-pilt ja SCL-mask
    gallery = forest_data.gallery_case(EXAMPLE_REGION, EXAMPLE_GROUP, ROOT)
    EXAMPLE_ID = int(gallery["case"]["id"])
    meta = gallery["metadata"]
    affine = Affine(*meta["transform"][:6])
    column, row, width, height = meta["window20m"]
    x0, y0 = affine * (column, row)
    x1, y1 = affine * (column+width, row+height)
    polygon = shape(meta["polygon_grid"])
    cx, cy = polygon.centroid.x, polygon.centroid.y
    relative = geometry_transform(lambda x,y,z=None: (np.asarray(x)-cx, np.asarray(y)-cy), polygon)
    extent = [x0-cx, x1-cx, y1-cy, y0-cy]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained")
    axes[0].imshow(np.clip(np.nan_to_num(gallery["rgb"])/.3, 0, 1)**.7,
                   extent=extent, interpolation="nearest")
    axes[1].imshow(np.isin(gallery["scl"], [4,5]), extent=extent,
                   cmap=ListedColormap(["#d8d8d8", "#6c985e"]), vmin=0, vmax=1,
                   interpolation="nearest")
    for ax in axes:
        boundary(ax, relative, color="#eda629", lw=1.7)
        ax.set(xlabel="Ida keskpunktist (m)", ylabel="Põhi keskpunktist (m)")
    axes[0].set_title("RGB · native 10 m")
    axes[1].set_title("Lubatud SCL-kategooriad · native 20 m")
    axes[1].legend(handles=[Patch(facecolor="#6c985e", label="SCL 4 / 5"),
                           Patch(facecolor="#d8d8d8", label="Muu / puuduv")],
                   loc="lower center", bbox_to_anchor=(.5,-.28), ncol=2, frameon=False)
    fig.suptitle(f"Eraldis {EXAMPLE_ID} · {pd.Timestamp(gallery['case']['scene']['datetime']):%d.%m.%Y}")
    finish(fig)
    return EXAMPLE_ID

def show_ndvi(observations, YEAR=2025, MIN_SPECIES_SHARE=.8):
    # Võrdle liikide hooajaprofiile
    eligible_observations = observations.loc[observations.year.eq(YEAR) & observations.main_species_share.ge(MIN_SPECIES_SHARE)]
    monthly_ndvi = (eligible_observations.groupby(["id","dominant_species","month"])["NDVI"]
               .median().dropna().reset_index())
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    monthly_stand_counts = {}
    for species_code, color, style in [("MA","#315b92","o-"),("KU","#727c32","s--"),("KS","#bb622d","^-")]:
        values = monthly_ndvi.loc[monthly_ndvi.dominant_species.eq(species_code)].groupby("month")["NDVI"]
        median_ndvi = values.median().reindex(range(3,12))
        lower_quartile, upper_quartile = [values.quantile(q).reindex(range(3,12)) for q in [.25,.75]]
        monthly_stand_counts[NAMES[species_code]] = values.count().reindex(range(3,12), fill_value=0)
        ax.plot(median_ndvi.index, median_ndvi, style, color=color, label=NAMES[species_code])
        ax.fill_between(median_ndvi.index, lower_quartile, upper_quartile, color=color, alpha=.12)
    ax.set(xticks=range(3,12), xlabel=f"Kuu, {YEAR}", ylabel="NDVI (ühikuta)",
           title=f"Hooajaprofiil · registriosakaal ≥ {MIN_SPECIES_SHARE:.0%}")
    ax.grid(axis="y", color="#dedede", lw=.5)
    ax.legend(frameon=False, ncol=3)
    finish(fig)
    display(pd.DataFrame(monthly_stand_counts).T.rename_axis("Kehtivaid eraldisi / kuu"))


# These helpers are written verbatim into notebooks/forest_views.py by the
# one-time notebook builder. They perform local array/metadata rendering only.
SCL_COLORS = ['#222222','#ff3333','#6b6b6b','#643c18','#4c954a','#dca553',
              '#2879b4','#c5c5c5','#e7dfe7','#eeeeee','#be8acb','#91e3f5']
SCL_NAMES = {0:'NoData',1:'Defektne',2:'Tume ala',3:'Vari',4:'Taimestik',5:'Taimestikuta',
             6:'Vesi',7:'Määramata',8:'Pilv, keskmine tõenäosus',9:'Pilv, kõrge tõenäosus',10:'Cirrus',11:'Lumi/jää'}


def _sparse_layer(ax, scene, values, colors, subpixels=False):
    polygon = geometry_transform(Transformer.from_crs(scene['polygon_crs'],scene['crs'],always_xy=True).transform,
                                 shape(scene['polygon']))
    center = np.array([polygon.centroid.x,polygon.centroid.y])
    relative = geometry_transform(lambda x,y,z=None:(np.asarray(x)-center[0],np.asarray(y)-center[1]),polygon)
    for i, xy in enumerate(scene['xy']):
        offsets = scene['subpixel_offsets_m'] if subpixels else [np.zeros(2)]
        step = 10 if subpixels else 20
        for j, offset in enumerate(offsets):
            value = values[i,j] if subpixels else values[i]
            color = colors(value) if np.isfinite(value).all() else '#d8d8d8'
            x,y = xy+offset-center
            ax.add_patch(Rectangle((x-step/2,y-step/2),step,step,facecolor=color,edgecolor='white',lw=.3))
    boundary(ax,relative,color='#5b5b5b',lw=1)
    xmin,ymin,xmax,ymax = relative.bounds
    ax.set(xlim=(xmin-15,xmax+15),ylim=(ymin-15,ymax+15),xlabel='Ida (m)',ylabel='Põhi (m)')
    ax.set_aspect('equal')


def show_inputs(scenes):
    fig, axes = plt.subplots(len(scenes),4,figsize=(12,4*len(scenes)),squeeze=False,layout='constrained')
    for row, scene in zip(axes,scenes):
        _sparse_layer(row[0],scene,scene['native10m'][...,[2,1,0]],lambda x:np.clip(x/.3,0,1)**.7,True)
        _sparse_layer(row[1],scene,scene['native10m'][...,[3,2,1]],lambda x:np.clip(x/.6,0,1)**.7,True)
        _sparse_layer(row[2],scene,scene['scl'],lambda x:SCL_COLORS[int(x)])
        _sparse_layer(row[3],scene,scene['valid_mask'],lambda x:'#4c954a' if x else '#d8d8d8')
        date=f"{pd.Timestamp(scene['timestamp']):%d.%m.%Y}"
        row[0].set_title(date+'\nRGB · 10 m')
        row[1].set_title('NIR/R/G · 10 m')
        row[2].set_title('SCL · 20 m')
        row[3].set_title(f"Mudeli mask\n{scene['valid_mask'].sum()}/{len(scene['xy'])} lubatud")
    used=sorted(set(int(x) for scene in scenes for x in scene['scl']))
    fig.legend(handles=[Patch(facecolor=SCL_COLORS[x],label=f'{x}: {SCL_NAMES[x]}') for x in used],
               loc='outside lower center',ncol=min(4,len(used)),frameon=False)
    fig.suptitle('Samad prooviruudud · toorpilt ja kvaliteedimask',fontsize=13)
    finish(fig)


def show_bands(scenes):
    fig,axes=plt.subplots(2*len(scenes),5,figsize=(12,5*len(scenes)),squeeze=False,layout='constrained')
    norm=plt.Normalize(0,.6)
    palette=plt.get_cmap('viridis')
    for row,scene in enumerate(scenes):
        for band,name in enumerate(scene['band_names']):
            ax=axes[row*2+band//5,band%5]
            _sparse_layer(ax,scene,scene['reflectance'][:,band],lambda x:palette(norm(x)))
            ax.set_title(f"{pd.Timestamp(scene['timestamp']):%d.%m} · {name}",fontsize=10)
            ax.tick_params(labelsize=8)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=palette),ax=axes.ravel().tolist(),shrink=.75,
                 label='Pinnapeegeldus (ühikuta), toorväärtus')
    finish(fig)


def load_scene_metadata(root, region):
    catalog=json.loads((root/f'data/frontier_v3/scenes/{region}/stac_candidates.json').read_text())['features']
    metadata=json.loads((root/f'data/frontier_v3/inputs/{region}/metadata.json').read_text())
    rows=[]
    for item in catalog:
        p=item['properties']
        rows.append({'scene_id':item['id'],'date':pd.Timestamp(p['datetime']),
                     'cloud_percent':p['eo:cloud_cover'],'sun_elevation':p['view:sun_elevation'],
                     'sun_azimuth':p['view:sun_azimuth'],'view_incidence':p['view:incidence_angle'],
                     'view_azimuth':p['view:azimuth'],'platform':p['platform'],
                     'processing_baseline':p['s2:processing_baseline'],'crs':p['proj:code'],
                     'tile':p['grid:code'],'retained':item['id'] in metadata.get('source_scene_ids', metadata['scenes']),
                     **{key:value for key,value in p.items() if key.endswith('_percentage')}})
    frame=pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
    assets=[]
    for name,asset in catalog[0]['assets'].items():
        raster=asset.get('raster:bands',[{}])[0]
        assets.append({'asset':name,'title':asset.get('title'),'resolution_m':asset.get('gsd',raster.get('spatial_resolution')),
                       'dtype':raster.get('data_type'),'unit':raster.get('unit'),'scale':raster.get('scale'),
                       'offset':raster.get('offset'),'nodata':raster.get('nodata'),
                       'bytes':asset.get('file:size'),'href':asset['href']})
    return frame,pd.DataFrame(assets)


def show_observation_metadata(metadata, scenes):
    fig,axes=plt.subplots(2,1,figsize=(10,5.3),sharex=True,layout='constrained')
    kept=metadata.loc[metadata.retained]
    for ax,column,title in zip(axes,['cloud_percent','sun_elevation'],['Tile pilvisus (%)','Päikese kõrgus (°)']):
        ax.scatter(metadata.date,metadata[column],s=20,color='#b8b8b8',label=f'Kataloog (pilvi <50%): {len(metadata)} stseeni')
        ax.scatter(kept.date,kept[column],s=40,color='#315b92',label=f'Säilitatud: {len(kept)} stseeni',zorder=3)
        for scene in scenes:
            match=metadata.loc[metadata.scene_id.eq(scene['scene_id'])]
            assert len(match)==1
            ax.scatter(match.date,match[column],s=90,facecolors='none',edgecolors='#bd622c',linewidths=2,zorder=4)
        ax.set(ylabel=title)
        ax.grid(axis='y',color='#dedede',lw=.5)
    axes[0].axhline(50,color='#737373',linestyle='--',lw=.8)
    axes[1].axhline(12,color='#737373',linestyle='--',lw=.8)
    axes[0].legend(frameon=False,ncol=2,loc='upper left')
    axes[1].set_xlabel('Tegelik vaatluskuupäev · ringiga juuni/novembri näidis')
    finish(fig)
    rows=[]
    for scene in scenes:
        p=metadata.loc[metadata.scene_id.eq(scene['scene_id'])].iloc[0]
        rows.append({'Kuupäev':f'{p.date:%d.%m.%Y}','Satelliit':p.platform,'Tile pilvi (%)':round(p.cloud_percent,2),
                     'Päike (°)':round(p.sun_elevation,2),'Vaade (°)':round(p.view_incidence,2),
                     'Lubatud ruudud':f"{scene['valid_mask'].sum()}/{len(scene['xy'])}"})
    display(pd.DataFrame(rows))


def show_radar(radar):
    fig,axes=plt.subplots(1,2,figsize=(8,3.7),layout='constrained')
    for ax,name in zip(axes,['vv','vh']):
        values=np.asarray(radar[name],float)
        valid=np.asarray(radar[name+'_valid'],bool)&np.isfinite(values)&(values>0)
        image=np.full(values.shape,np.nan)
        image[valid]=10*np.log10(values[valid])
        im=ax.imshow(image,cmap='gray',vmin=-30,vmax=0,extent=[-160,160,-160,160],interpolation='nearest')
        ax.set(title=name.upper()+' · 10 m',xlabel='Ida akna keskpunktist (m)',ylabel='Põhi (m)')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Gamma intensity (dB)',shrink=.8)
    fig.suptitle('Sentinel-1 · 14.07.2025 · teine koht kui S2 näide',fontsize=12)
    finish(fig)
