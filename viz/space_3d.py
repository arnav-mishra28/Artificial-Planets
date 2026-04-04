import plotly.graph_objects as go
import numpy as np

def render_cosmos(planet_trajectories, star_color="yellow"):
    fig = go.Figure()

    # 1. Add Star at center
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode='markers', 
                               marker=dict(size=12, color=star_color), name="Star"))

    # 2. Add Planets and Orbits
    colors = ['blue', 'green', 'red', 'orange', 'purple']
    for i, traj in enumerate(planet_trajectories):
        # traj is an array of [x, y, z] positions over time
        fig.add_trace(go.Scatter3d(x=traj[:,0], y=traj[:,1], z=traj[:,2], 
                                   mode='lines', line=dict(width=2, color=colors[i % 5]), 
                                   name=f"Planet {i+1} Orbit"))
        
        # Current Position
        fig.add_trace(go.Scatter3d(x=[traj[-1,0]], y=[traj[-1,1]], z=[traj[-1,2]], 
                                   mode='markers', marker=dict(size=6, color=colors[i % 5]), 
                                   name=f"Planet {i+1} Current"))

    fig.update_layout(template="plotly_dark", scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False))
    fig.show()