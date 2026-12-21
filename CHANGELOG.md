# Change Log

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [1.5.0] - 2026-12-21

### Added
* support for NC36
* Fall back to the CPU with a clear error in the log when CUDA is not available

### Changed
* The downloaded model is kept in the persistent storage, so an app update no longer downloads it again. After this update it is downloaded once more (about 7 GB)
* Python dependencies are managed with poetry
* The image is built on python:3.11-slim instead of the CUDA base image, which makes it smaller
* Updated transformers to 5.x and diffusers to 0.43
* HaRP: FRP is installed from its releases

### Fixed
* Retry the task poll on connection errors instead of logging them as errors

## [1.4.0] - 2026-07-31

### Added
* support for NC35
* Image generation prompt improvement

## [1.3.0] - 2026-01-26

### Changed
* bumped max NC version to 34

## [1.2.1] - 2026-01-12

### Changed
- Refactor scheduling

## [1.2.0] - 2025-12-19

### Added
- Add AI watermarks to generated images
- Implement trigger_handler
- bumped max NC version to 33

### Changed
- updated nc_py_api

## [1.1.0] - 2025-04-22

### Added
* HaRP support 
* default number of 1 for generating images
* allowing different image sizes

### Changed
* bumped max NC version to 32

### Fixed
* CPU support

## [1.0.6] - 2025-04-22

### Fixed

* Fixed build

## [1.0.5] - 2025-04-22

### Fixed

* Fixed build

## [1.0.4] - 2025-04-22

### Fixed

* Reduce VRAM usage

## [1.0.3] - 2025-02-21

### Fixed
* fix: Defer model loading
* fix: Only send warning+ logs to nextcloud server
* fix: Use Nextcloud-AI hf repo
* fix: Sleep for longer if errors occur
* fix: Do not check for tasks if disabled

## [1.0.2] - 2024-12-09

### Fixed

- Fixed build

## [1.0.1] - 2024-12-09

### Fixed

- Fixed build

## [1.0.0] - 2024-12-09

Initial release