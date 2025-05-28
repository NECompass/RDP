# rdp_group_2 🤖
Praxisseminar Roboterdynamik -- Group 2

## Project  Overview
This project is developed for the Praxisseminar Roboterdynamik (Practical Seminar on Robot Dynamics) by Group 2. The goal is to implement and analyze algorithms related to robot dynamics. 

## Completed Tasks
- ABB GoFa robot configuration
- Direct kinematics computation (position, velocity, acceleration, and Jacobian)
- Unit testing for direct kinematics

## Installation

1. Clone this repository:
   ```sh
   git clone https://github.com/yourusername/rdp_group_2.git
   cd rdp_group_2
   ```

2. Create and activate a Python virtual environment (Python 3.10+ recommended):
   ```sh
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies :
   ```sh
   pip install -r requirements.txt
   ```

## Usage

1. Activate the virtual environment:
   ```sh
   source venv/bin/activate
   ```

2. Run unittest :
   ```sh
   python3 -m unittest
   ```

3. Run the main program :
   ```sh
   python3 scripts/direct_kinematics.py
   ```


## Requirements
- Python 3.10 or higher
- See `requirements.txt` for Python dependencies

## Project Structure

```
rdp_group_2/
├── rdplib/                  # robot dynamics library
├── scripts/                 # Main logic scripts
│   └── direct_kinematics.py
├── testing/                 # Unit tests
├── .gitignore               # Git ignore rules
├── requirements.txt
└── README.md
```

## Development Roadmap

- [x] ✅ Direct kinematics: position, velocity, acceleration, Jacobian
- [x] ✅ Unit testing for direct kinematics
- [ ] ⭕ Inverse kinematics
- [ ] ⭕ Dynamic
- [ ] ⭕ Plannung
- [ ] ⭕ Regelung

## Support
For help, please open an issue or contact the project authors by email.

## Authors and acknowledgment
- Chaoyu Zeng
- Jiaqi Wen
- Zhuo Chen

## License
MIT License

## Project status
The project is under active development. The first task (direct kinematics) has been completed.